//===- DiffeGradientUtils.cpp - Helper class and utilities for AD ---------===//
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

#include <string>

#include "DiffeGradientUtils.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"

#include "llvm/IR/BasicBlock.h"
#include "llvm/IR/DebugInfoMetadata.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/Type.h"
#include "llvm/IR/Value.h"

#include "llvm/Transforms/Utils/BasicBlockUtils.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"

#include "LibraryFuncs.h"
#include "Utils.h"

using namespace llvm;

namespace {
bool elementwiseReadForContext(const Instruction *orig, const Value *origptr) {
  if (orig) {
    if (const Function *F = orig->getFunction()) {
      if (F->hasFnAttribute("enzyme_elementwise_read")) {
        return true;
      }
    }
  }
  const Value *base = getBaseObject(origptr);
  if (auto *arg = dyn_cast<Argument>(base)) {
    if (const Function *F = arg->getParent()) {
      return F->getAttributes().hasParamAttr(arg->getArgNo(),
                                             "enzyme_elementwise_read");
    }
  }
  return false;
}
} // namespace

DiffeGradientUtils::DiffeGradientUtils(
    EnzymeLogic &Logic, Function *newFunc_, Function *oldFunc_,
    TargetLibraryInfo &TLI, TypeAnalysis &TA, TypeResults TR,
    ValueToValueMapTy &invertedPointers_,
    const SmallPtrSetImpl<Value *> &constantvalues_,
    const SmallPtrSetImpl<Value *> &returnvals_, DIFFE_TYPE ActiveReturn,
    bool shadowReturnUsed, ArrayRef<DIFFE_TYPE> constant_values,
    llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> &origToNew_,
    DerivativeMode mode, bool runtimeActivity, bool strongZero, unsigned width,
    bool omp)
    : GradientUtils(Logic, newFunc_, oldFunc_, TLI, TA, TR, invertedPointers_,
                    constantvalues_, returnvals_, ActiveReturn,
                    shadowReturnUsed, constant_values, origToNew_, mode,
                    runtimeActivity, strongZero, width, omp) {
  if (oldFunc_->empty())
    return;
  assert(reverseBlocks.size() == 0);
  if (mode == DerivativeMode::ForwardMode ||
      mode == DerivativeMode::ForwardModeError ||
      mode == DerivativeMode::ForwardModeSplit) {
    return;
  }
  for (BasicBlock *BB : originalBlocks) {
    if (BB == inversionAllocs)
      continue;
    BasicBlock *RBB =
        BasicBlock::Create(BB->getContext(), "invert" + BB->getName(), newFunc);
    reverseBlocks[BB].push_back(RBB);
    reverseBlockToPrimal[RBB] = BB;
  }
  assert(reverseBlocks.size() != 0);
}

DiffeGradientUtils *DiffeGradientUtils::CreateFromClone(
    EnzymeLogic &Logic, DerivativeMode mode, bool runtimeActivity,
    bool strongZero, unsigned width, Function *todiff, TargetLibraryInfo &TLI,
    TypeAnalysis &TA, FnTypeInfo &oldTypeInfo, DIFFE_TYPE retType,
    bool shadowReturn, bool diffeReturnArg, ArrayRef<DIFFE_TYPE> constant_args,
    bool returnTape, bool returnPrimal, Type *additionalArg, bool omp) {
  Function *oldFunc = todiff;
  assert(mode == DerivativeMode::ReverseModeGradient ||
         mode == DerivativeMode::ReverseModeCombined ||
         mode == DerivativeMode::ForwardMode ||
         mode == DerivativeMode::ForwardModeSplit ||
         mode == DerivativeMode::ForwardModeError);
  ValueToValueMapTy invertedPointers;
  SmallPtrSet<Value *, 2> returnvals;
  llvm::ValueMap<const llvm::Value *, AssertingReplacingVH> originalToNew;

  SmallPtrSet<Value *, 4> constant_values;
  SmallPtrSet<Value *, 4> nonconstant_values;

  std::string prefix;

  switch (mode) {
  case DerivativeMode::ForwardModeError:
  case DerivativeMode::ForwardMode:
  case DerivativeMode::ForwardModeSplit:
    prefix = "fwddiffe";
    break;
  case DerivativeMode::ReverseModeCombined:
  case DerivativeMode::ReverseModeGradient:
    prefix = "diffe";
    break;
  case DerivativeMode::ReverseModePrimal:
    llvm_unreachable("invalid DerivativeMode: ReverseModePrimal\n");
  }

  if (width > 1)
    prefix += std::to_string(width);

  auto newFunc = Logic.PPC.CloneFunctionWithReturns(
      mode, width, oldFunc, invertedPointers, constant_args, constant_values,
      nonconstant_values, returnvals, returnTape, returnPrimal,
      (mode == DerivativeMode::ReverseModeGradient) ? false : shadowReturn,
      prefix + oldFunc->getName(), &originalToNew,
      /*diffeReturnArg*/ diffeReturnArg, additionalArg);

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

  auto res = new DiffeGradientUtils(
      Logic, newFunc, oldFunc, TLI, TA, TR, invertedPointers, constant_values,
      nonconstant_values, retType, shadowReturn, constant_args, originalToNew,
      mode, runtimeActivity, strongZero, width, omp);

  return res;
}

// A conversion to double can receive an adjoint outside the range of float.
// Follow the local arithmetic backwards before allocating any slots. In
// particular, the first writer of a shared slot need not be the wide use.
void DiffeGradientUtils::planAdjointPrecision() {
  SmallVector<Value *, 8> work;
  for (auto &BB : *oldFunc)
    for (auto &I : BB)
      if (auto *ext = dyn_cast<FPExtInst>(&I))
        if (ext->getDestTy()->getScalarType()->isDoubleTy() &&
            ext->getSrcTy()->getScalarType()->isFloatTy() &&
            !isConstantInstruction(ext))
          work.push_back(ext->getOperand(0));

  while (!work.empty()) {
    auto *v = work.pop_back_val();
    if (!v->getType()->getScalarType()->isFloatTy() || wideAdjoints.count(v) ||
        isConstantValue(v))
      continue;

    // Accumulate all contributions to a scalar before rounding for the
    // caller or the shadow store. Vector loads can have partial byte updates.
    if (v->getType()->isFloatTy() && (isa<Argument>(v) || isa<LoadInst>(v))) {
      wideAdjoints.insert(v);
      continue;
    }
    auto *I = dyn_cast<Instruction>(v);
    if (!I)
      continue;
    switch (I->getOpcode()) {
    case Instruction::FAdd:
    case Instruction::FSub:
    case Instruction::FMul:
    case Instruction::FDiv:
    case Instruction::FNeg:
    case Instruction::PHI:
    case Instruction::Select:
      wideAdjoints.insert(v);
      for (Value *operand : I->operands())
        work.push_back(operand);
      break;
    default:
      // Other rules, including calls, keep their declared types.
      break;
    }
  }
}

static Type *doublePrecision(Type *ty) {
  Type *wide = Type::getDoubleTy(ty->getContext());
  if (auto *VT = dyn_cast<VectorType>(ty))
    return VectorType::get(wide, VT->getElementCount());
  return wide;
}

Type *DiffeGradientUtils::adjointType(Value *val) const {
  auto *ty = val->getType();
  return wideAdjoints.count(val) ? doublePrecision(ty) : ty;
}

// Convert just the float/double pair in the plan. A batch can be updated
// as one array or one lane at a time. Leave other mismatches diagnostic.
static Value *castAdjoint(DiffeGradientUtils &G, IRBuilder<> &B, Value *v,
                          Type *dest, Type *narrow) {
  if (v->getType() == dest || !narrow->getScalarType()->isFloatTy())
    return v;
  bool batch = dest->isArrayTy();
  auto *wide = doublePrecision(narrow);
  auto *srcTy = batch ? G.getShadowType(narrow) : narrow;
  auto *dstTy = batch ? G.getShadowType(wide) : wide;
  Type *laneTy = wide;
  if (dest == srcTy) {
    std::swap(srcTy, dstTy);
    laneTy = narrow;
  }
  if (v->getType() != srcTy || dest != dstTy)
    return v;
  if (!batch)
    return B.CreateFPCast(v, dest);
  return G.applyChainRule(
      laneTy, B, [&](Value *d) { return B.CreateFPCast(d, laneTy); }, v);
}

AllocaInst *DiffeGradientUtils::getDifferential(Value *val) {
  assert(mode != DerivativeMode::ForwardMode);
  assert(mode != DerivativeMode::ForwardModeSplit);
  assert(mode != DerivativeMode::ForwardModeError);
  assert(val);
#ifndef NDEBUG
  if (auto arg = dyn_cast<Argument>(val))
    assert(arg->getParent() == oldFunc);
  if (auto inst = dyn_cast<Instruction>(val))
    assert(inst->getParent()->getParent() == oldFunc);
#endif
  assert(inversionAllocs);

  Type *type = getShadowType(adjointType(val));
  if (differentials.find(val) == differentials.end()) {
    IRBuilder<> entryBuilder(inversionAllocs);
    entryBuilder.setFastMathFlags(getFast());
    differentials[val] =
        entryBuilder.CreateAlloca(type, nullptr, val->getName() + "'de");
    auto Alignment =
        oldFunc->getParent()->getDataLayout().getPrefTypeAlign(type);
    differentials[val]->setAlignment(Alignment);
    ZeroMemory(entryBuilder, type, differentials[val],
               /*isTape*/ false);
  }
#if LLVM_VERSION_MAJOR < 17
  if (val->getContext().supportsTypedPointers()) {
    assert(differentials[val]->getType()->getPointerElementType() == type);
  }
#endif
  return differentials[val];
}

Value *DiffeGradientUtils::diffe(Value *val, IRBuilder<> &BuilderM) {
#ifndef NDEBUG
  if (auto arg = dyn_cast<Argument>(val))
    assert(arg->getParent() == oldFunc);
  if (auto inst = dyn_cast<Instruction>(val))
    assert(inst->getParent()->getParent() == oldFunc);
#endif

  if (isConstantValue(val)) {
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *val << "\n";
    assert(0 && "getting diffe of constant value");
  }
  if (mode == DerivativeMode::ForwardMode ||
      mode == DerivativeMode::ForwardModeSplit ||
      mode == DerivativeMode::ForwardModeError)
    return invertPointerM(val, BuilderM);
  if (val->getType()->isPointerTy()) {
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *val << "\n";
  }
  assert(!val->getType()->isPointerTy());
  assert(!val->getType()->isVoidTy());
  auto *slot = getDifferential(val);
  auto *diff = BuilderM.CreateLoad(slot->getAllocatedType(), slot);
  if (isa<Argument>(val) || isa<LoadInst>(val))
    return castAdjoint(*this, BuilderM, diff, getShadowType(val->getType()),
                       val->getType());
  return diff;
}

/// Whether the bits of the integer `val`, or a part of them, are read as a
/// floating point number, here or in a function that gets them. An integer from
/// which a number is computed, such as an exponent that is shifted into place,
/// does not count.
static bool isReadAsNumber(Value *val, SmallPtrSetImpl<Value *> &seen) {
  if (!seen.insert(val).second)
    return false;
  for (auto &use : val->uses()) {
    auto user = dyn_cast<Instruction>(use.getUser());
    if (!user)
      continue;
    if (auto call = dyn_cast<CallBase>(user)) {
      auto called = getFunctionFromCall(call);
      if (called && !called->empty() && call->isArgOperand(&use) &&
          call->getArgOperandNo(&use) < called->arg_size() &&
          isReadAsNumber(called->getArg(call->getArgOperandNo(&use)), seen))
        return true;
      continue;
    }
    if (isa<BitCastInst>(user) && user->getType()->isFPOrFPVectorTy())
      return true;
    if ((isa<BitCastInst, TruncInst, ZExtInst, FreezeInst, PHINode, SelectInst,
             ExtractElementInst>(user) ||
         user->getOpcode() == Instruction::LShr ||
         user->getOpcode() == Instruction::AShr ||
         user->getOpcode() == Instruction::And) &&
        isReadAsNumber(user, seen))
      return true;
  }
  return false;
}

SmallVector<SelectInst *, 4> DiffeGradientUtils::addToDiffe(
    Value *val, Value *dif, IRBuilder<> &BuilderM, Type *addingType,
    unsigned start, unsigned size, llvm::ArrayRef<llvm::Value *> idxs,
    llvm::Value *mask, size_t ignoreFirstSlicesOfDif) {
  assert(addingType);
  auto &DL = oldFunc->getParent()->getDataLayout();
  Type *VT = val->getType();
  for (auto cv : idxs) {
    auto i = dyn_cast<ConstantInt>(cv)->getSExtValue();
    if (auto ST = dyn_cast<StructType>(VT)) {
      VT = ST->getElementType(i);
      continue;
    }
    if (auto AT = dyn_cast<ArrayType>(VT)) {
      assert((size_t)i < AT->getNumElements());
      VT = AT->getElementType();
      continue;
    }
    assert(0 && "illegal indexing type");
  }
  auto storeSize = (DL.getTypeSizeInBits(VT) + 7) / 8;

  assert(start < storeSize);
  assert(start + size <= storeSize);

  // If VT is a struct type the addToDiffe algorithm will lose type information
  // so we do the recurrence here, with full type information.
  if (start == 0 && size == storeSize && !isa<StructType>(VT)) {
    if (getWidth() == 1) {
      SmallVector<unsigned, 1> eidxs;
      for (auto idx : idxs.slice(ignoreFirstSlicesOfDif)) {
        eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());
      }
      return addToDiffe(val, extractMeta(BuilderM, dif, eidxs), BuilderM,
                        addingType, idxs, mask);
    } else {
      SmallVector<SelectInst *, 4> res;
      for (unsigned j = 0; j < getWidth(); j++) {
        SmallVector<Value *, 1> lidxs;
        SmallVector<unsigned, 1> eidxs = {(unsigned)j};
        lidxs.push_back(
            ConstantInt::get(Type::getInt32Ty(val->getContext()), j));
        for (auto idx : idxs.slice(ignoreFirstSlicesOfDif)) {
          eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());
        }
        for (auto idx : idxs) {
          lidxs.push_back(idx);
        }
        for (auto v : addToDiffe(val, extractMeta(BuilderM, dif, eidxs),
                                 BuilderM, addingType, lidxs, mask))
          res.push_back(v);
      }
      return res;
    }
  }
  if (auto ST = dyn_cast<StructType>(VT)) {
    auto SL = DL.getStructLayout(ST);
    auto left_idx = SL->getElementContainingOffset(start);
    auto right_idx = ST->getNumElements();
    if (storeSize != start + size) {
      right_idx = SL->getElementContainingOffset(start + size);
      // If this doesn't cleanly end the window, make sure we do a partial
      // accumulate for the remaining part in right_idx.
      if (SL->getElementOffset(right_idx) != start + size)
        right_idx++;
    }
    SmallVector<SelectInst *, 4> res;
    for (auto i = left_idx; i < right_idx; i++) {
      auto subType = ST->getElementType(i);
      SmallVector<Value *, 1> lidxs(idxs.begin(), idxs.end());
      lidxs.push_back(ConstantInt::get(Type::getInt32Ty(val->getContext()), i));
      auto sub_start =
          (i == left_idx) ? (start - (unsigned)SL->getElementOffset(i)) : 0;
      auto subTypeSize = (DL.getTypeSizeInBits(subType) + 7) / 8;
      auto sub_end = (i == right_idx - 1)
                         ? min(start + size - (unsigned)SL->getElementOffset(i),
                               (unsigned)subTypeSize)
                         : subTypeSize;
      for (auto v :
           addToDiffe(val, dif, BuilderM, addingType, sub_start,
                      sub_end - sub_start, lidxs, mask, ignoreFirstSlicesOfDif))
        res.push_back(v);
    }
    return res;
  }

  if (auto AT = dyn_cast<ArrayType>(VT)) {
    auto subType = AT->getElementType();
    auto subTypeSize = (DL.getTypeSizeInBits(subType) + 7) / 8;
    auto left_idx = start / subTypeSize;
    auto right_idx = AT->getNumElements();
    if (storeSize != start + size) {
      right_idx = (start + size) / subTypeSize;
      // If this doesn't cleanly end the window, make sure we do a partial
      // accumulate for the remaining part in right_idx.
      if (right_idx * subTypeSize != start + size)
        right_idx++;
    }
    SmallVector<SelectInst *, 4> res;
    for (auto i = left_idx; i < right_idx; i++) {
      SmallVector<Value *, 1> lidxs(idxs.begin(), idxs.end());
      lidxs.push_back(ConstantInt::get(Type::getInt32Ty(val->getContext()), i));
      auto sub_start = (i == left_idx) ? (start - (i * subTypeSize)) : 0;
      auto sub_end = (i == right_idx - 1)
                         ? min(start + size - (unsigned)(i * subTypeSize),
                               (unsigned)subTypeSize)
                         : subTypeSize;
      for (auto v :
           addToDiffe(val, dif, BuilderM, addingType, sub_start,
                      sub_end - sub_start, lidxs, mask, ignoreFirstSlicesOfDif))
        res.push_back(v);
    }
    return res;
  }

  if (auto VecT = dyn_cast<VectorType>(VT)) {
    if (!VecT->getElementCount().isScalable()) {
      Type *elemTy = VecT->getElementType();
      auto elemBytes = (DL.getTypeSizeInBits(elemTy) + 7) / 8;

      // Only handle element-aligned windows
      if (elemBytes != 0 && start % elemBytes == 0 && size % elemBytes == 0) {
        unsigned left_idx = start / elemBytes;
        unsigned right_idx = (start + size) / elemBytes; // exclusive

        unsigned numElts = VecT->getElementCount().getFixedValue();
        if (left_idx > numElts)
          left_idx = numElts;
        if (right_idx > numElts)
          right_idx = numElts;

        auto maskVec = [&](Value *dsub) -> Value * {
          if (left_idx == 0 && right_idx == numElts)
            return dsub;
          Value *masked = Constant::getNullValue(VT);
          for (unsigned i = left_idx; i < right_idx; i++) {
            Value *vidx =
                ConstantInt::get(Type::getInt32Ty(val->getContext()), i);
            Value *el = BuilderM.CreateExtractElement(dsub, vidx);
            masked = BuilderM.CreateInsertElement(masked, el, vidx);
          }
          return masked;
        };

        if (getWidth() == 1) {
          SmallVector<unsigned, 1> eidxs;
          for (auto idx : idxs.slice(ignoreFirstSlicesOfDif))
            eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());

          Value *subdif = extractMeta(BuilderM, dif, eidxs);
          return addToDiffe(val, maskVec(subdif), BuilderM, addingType, idxs,
                            mask);
        } else {
          SmallVector<SelectInst *, 4> res;
          for (unsigned j = 0; j < getWidth(); j++) {
            SmallVector<Value *, 1> lidxs;
            SmallVector<unsigned, 1> eidxs = {(unsigned)j};

            lidxs.push_back(
                ConstantInt::get(Type::getInt32Ty(val->getContext()), j));
            for (auto idx : idxs.slice(ignoreFirstSlicesOfDif))
              eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());
            for (auto idx : idxs)
              lidxs.push_back(idx);

            Value *subdif = extractMeta(BuilderM, dif, eidxs);
            for (auto v : addToDiffe(val, maskVec(subdif), BuilderM, addingType,
                                     lidxs, mask))
              res.push_back(v);
          }
          return res;
        }
      }
    }
  }

  auto addingSize = addingType ? (DL.getTypeSizeInBits(addingType) + 7) / 8 : 0;
  if (size < storeSize && addingType && !mask && addingSize != 0 &&
      size % addingSize == 0 && start % addingSize == 0) {
    if (getWidth() == 1) {
      SmallVector<unsigned, 1> eidxs;
      for (auto idx : idxs.slice(ignoreFirstSlicesOfDif)) {
        eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());
      }
      Value *subdif = extractMeta(BuilderM, dif, eidxs);
      IRBuilder<> A(inversionAllocs);
      auto Al = A.CreateAlloca(subdif->getType());
      BuilderM.CreateStore(subdif, Al);
      if (start > 0) {
        Value *ptr_i8 = BuilderM.CreatePointerCast(
            Al, getUnqual(Type::getInt8Ty(val->getContext())));
        BuilderM.CreateMemSet(ptr_i8, BuilderM.getInt8(0), start,
                              MaybeAlign(1));
      }
      if (storeSize > start + size) {
        Value *ptr_i8 = BuilderM.CreatePointerCast(
            Al, getUnqual(Type::getInt8Ty(val->getContext())));
        Value *gep = BuilderM.CreateInBoundsGEP(
            Type::getInt8Ty(val->getContext()), ptr_i8,
            ConstantInt::get(Type::getInt64Ty(val->getContext()),
                             start + size));
        BuilderM.CreateMemSet(gep, BuilderM.getInt8(0),
                              storeSize - start - size, MaybeAlign(1));
      }
      Value *new_dif = BuilderM.CreateLoad(subdif->getType(), Al);
      return addToDiffe(val, new_dif, BuilderM, addingType, 0, storeSize, idxs,
                        mask, idxs.size());
    } else {
      SmallVector<unsigned, 1> eidxs;
      for (auto idx : idxs.slice(ignoreFirstSlicesOfDif)) {
        eidxs.push_back((unsigned)cast<ConstantInt>(idx)->getZExtValue());
      }
      Value *subdif = extractMeta(BuilderM, dif, eidxs);
      IRBuilder<> A(inversionAllocs);
      auto Al = A.CreateAlloca(subdif->getType());
      BuilderM.CreateStore(subdif, Al);
      if (start > 0) {
        for (unsigned j = 0; j < getWidth(); j++) {
          Value *Idxs[] = {
              ConstantInt::get(Type ::getInt64Ty(val->getContext()), 0),
              ConstantInt::get(Type::getInt32Ty(val->getContext()), j)};
          Value *Alj = BuilderM.CreateInBoundsGEP(subdif->getType(), Al, Idxs);
          Value *ptr_i8 = BuilderM.CreatePointerCast(
              Alj, getUnqual(Type::getInt8Ty(val->getContext())));
          BuilderM.CreateMemSet(ptr_i8, BuilderM.getInt8(0), start,
                                MaybeAlign(1));
        }
      }
      if (storeSize > start + size) {
        for (unsigned j = 0; j < getWidth(); j++) {
          Value *Idxs[] = {
              ConstantInt::get(Type ::getInt64Ty(val->getContext()), 0),
              ConstantInt::get(Type::getInt32Ty(val->getContext()), j)};
          Value *Alj = BuilderM.CreateInBoundsGEP(subdif->getType(), Al, Idxs);
          Value *ptr_i8 = BuilderM.CreatePointerCast(
              Alj, getUnqual(Type::getInt8Ty(val->getContext())));
          Value *gep = BuilderM.CreateInBoundsGEP(
              Type::getInt8Ty(val->getContext()), ptr_i8,
              ConstantInt::get(Type::getInt64Ty(val->getContext()),
                               start + size));
          BuilderM.CreateMemSet(gep, BuilderM.getInt8(0),
                                storeSize - start - size, MaybeAlign(1));
        }
      }
      Value *new_dif = BuilderM.CreateLoad(subdif->getType(), Al);
      return addToDiffe(val, new_dif, BuilderM, addingType, 0, storeSize, idxs,
                        mask, idxs.size());
    }
  }

  std::string s;
  llvm::raw_string_ostream ss(s);
  ss << "Unhandled accumulate with partial sizes:\n";
  ss << " val: " << *val << "\n";
  ss << " VT: " << *VT << " idxs:{";
  for (auto idx : idxs)
    ss << *idx << ",";
  ss << "} start=" << start << " size=" << size << " storeSize=" << storeSize
     << " val=" << *val << "\n";
  if (addingType)
    ss << " addingType: " << *addingType << "\n";
  else
    ss << " addingType: null\n";
  if (CustomErrorHandler) {
    LLVMBuilderRef BR = startCallbackBuilder(BuilderM);
    CustomErrorHandler(ss.str().c_str(), wrap(val), ErrorType::NoAccumulate,
                       nullptr, nullptr, BR);
    finishCallbackBuilder(BR, BuilderM);
  } else {
    DebugLoc loc;
    if (auto inst = dyn_cast<Instruction>(val))
      EmitFailure("UnhandledAccumulate", inst->getDebugLoc(), inst, ss.str());
    else {
      llvm::errs() << ss.str() << "\n";
      llvm_unreachable("UnhandledAccumulate");
    }
  }
  return {};
}

static bool isZero(llvm::Constant *cst) {
#if LLVM_VERSION_MAJOR >= 22
  return cst->isNullValue() || cst->isNegativeZeroValue();
#else
  return cst->isZeroValue();
#endif
}

static Value *addAdjointContribution(IRBuilder<> &B, Value *old, Value *inc,
                                     bool reassociate) {
  IRBuilder<>::FastMathFlagGuard guard(B);
  if (reassociate) {
    auto flags = B.getFastMathFlags();
    flags.setAllowReassoc();
    B.setFastMathFlags(flags);
  }
  if (auto BI = dyn_cast<BinaryOperator>(inc))
    if (auto C = dyn_cast<ConstantFP>(BI->getOperand(0)))
      if (BI->getOpcode() == BinaryOperator::FSub && C->isZero())
        return B.CreateFSub(old, BI->getOperand(1));
  return B.CreateFAdd(old, inc);
}

// The first byte of the part of `val` that `idxs` selects, which has the type
// `T`, if that part may hold numbers of other types than its own. With several
// directions the first index selects one of them.
static std::optional<size_t> offsetOfPart(DiffeGradientUtils &gutils,
                                          Value *val, ArrayRef<Value *> idxs,
                                          Type *T) {
  auto &DL = gutils.oldFunc->getParent()->getDataLayout();
  if (isa<ScalableVectorType>(T) || isa<ScalableVectorType>(val->getType()) ||
      !(T->isIntOrIntVectorTy() || T->isFPOrFPVectorTy()) ||
      DL.getTypeSizeInBits(T) % 8 != 0)
    return std::nullopt;
  if (gutils.getWidth() > 1 && !idxs.empty())
    idxs = idxs.drop_front();
  if (!llvm::all_of(idxs, [](Value *v) { return isa<ConstantInt>(v); }))
    return std::nullopt;
  // The first index of `getIndexedOffsetInType` steps over whole values.
  SmallVector<Value *, 4> path = {
      ConstantInt::get(Type::getInt32Ty(val->getContext()), 0)};
  path.append(idxs.begin(), idxs.end());
  return DL.getIndexedOffsetInType(val->getType(), path);
}

SmallVector<SelectInst *, 4>
DiffeGradientUtils::addToDiffe(Value *val, Value *dif, IRBuilder<> &BuilderM,
                               Type *addingType, ArrayRef<Value *> idxs,
                               Value *mask) {
  assert(mode == DerivativeMode::ReverseModeGradient ||
         mode == DerivativeMode::ReverseModeCombined);

#ifndef NDEBUG
  if (auto arg = dyn_cast<Argument>(val))
    assert(arg->getParent() == oldFunc);
  if (auto inst = dyn_cast<Instruction>(val))
    assert(inst->getParent()->getParent() == oldFunc);
#endif

  SmallVector<SelectInst *, 4> addedSelects;

  const bool reassociate =
      canReassociateAdjoint(val, BuilderM.GetInsertBlock());
  auto faddForNeg = [&](Value *old, Value *inc, bool san) {
    Value *res = addAdjointContribution(BuilderM, old, inc, reassociate);
    if (san)
      res = SanitizeDerivatives(val, res, BuilderM, mask);
    return res;
  };

  auto faddForSelect = [&](Value *old, Value *dif) -> Value * {
    // A reassociable sum stays a chain of fadds, the form LLVM vectorizes as a
    // reduction. A select of the sum (as for a strong zero) would need every
    // fast-math flag and the sum in its false arm (isConditionalRdxPattern).
    if (reassociate)
      return faddForNeg(old, dif, true);

    //! optimize fadd of select to select of fadd
    if (SelectInst *select = dyn_cast<SelectInst>(dif)) {
      if (Constant *ci = dyn_cast<Constant>(select->getTrueValue())) {
        if (isZero(ci)) {
          SelectInst *res = cast<SelectInst>(BuilderM.CreateSelect(
              select->getCondition(), old,
              faddForNeg(old, select->getFalseValue(), false)));
          addedSelects.push_back(res);
          return SanitizeDerivatives(val, res, BuilderM, mask);
        }
      }
      if (Constant *ci = dyn_cast<Constant>(select->getFalseValue())) {
        if (isZero(ci)) {
          SelectInst *res = cast<SelectInst>(BuilderM.CreateSelect(
              select->getCondition(),
              faddForNeg(old, select->getTrueValue(), false), old));
          addedSelects.push_back(res);
          return SanitizeDerivatives(val, res, BuilderM, mask);
        }
      }
    }

    //! optimize fadd of bitcast select to select of bitcast fadd
    if (BitCastInst *bc = dyn_cast<BitCastInst>(dif)) {
      if (SelectInst *select = dyn_cast<SelectInst>(bc->getOperand(0))) {
        if (Constant *ci = dyn_cast<Constant>(select->getTrueValue())) {
          if (isZero(ci)) {
            SelectInst *res = cast<SelectInst>(BuilderM.CreateSelect(
                select->getCondition(), old,
                faddForNeg(old,
                           BuilderM.CreateCast(bc->getOpcode(),
                                               select->getFalseValue(),
                                               bc->getDestTy()),
                           false)));
            addedSelects.push_back(res);
            return SanitizeDerivatives(val, res, BuilderM, mask);
          }
        }
        if (Constant *ci = dyn_cast<Constant>(select->getFalseValue())) {
          if (isZero(ci)) {
            SelectInst *res = cast<SelectInst>(BuilderM.CreateSelect(
                select->getCondition(),
                faddForNeg(old,
                           BuilderM.CreateCast(bc->getOpcode(),
                                               select->getTrueValue(),
                                               bc->getDestTy()),
                           false),
                old));
            addedSelects.push_back(res);
            return SanitizeDerivatives(val, res, BuilderM, mask);
          }
        }
      }
    }

    // fallback
    return faddForNeg(old, dif, true);
  };

  if (val->getType()->isPointerTy()) {
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *val << "\n";
  }
  if (isConstantValue(val)) {
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *val << "\n";
  }
  assert(!val->getType()->isPointerTy());
  assert(!isConstantValue(val));

  auto *slot = getDifferential(val);
  auto *slotTy = slot->getAllocatedType();
  Value *ptr = slot;

  Value *old;
  if (idxs.size() != 0) {
    SmallVector<Value *, 4> sv = {
        ConstantInt::get(Type::getInt32Ty(val->getContext()), 0)};
    for (auto i : idxs)
      sv.push_back(i);
    ptr = BuilderM.CreateInBoundsGEP(slotTy, ptr, sv);
    old =
        BuilderM.CreateLoad(GetElementPtrInst::getIndexedType(slotTy, sv), ptr);
  } else {
    old = BuilderM.CreateLoad(slotTy, ptr);
  }
  if (!wideAdjoints.empty() && dif->getType() != old->getType())
    dif = castAdjoint(*this, BuilderM, dif, old->getType(), val->getType());
  if (dif->getType() != old->getType()) {
    if (auto inst = dyn_cast<Instruction>(val)) {
      EmitFailure("IllegalAddingType", inst->getDebugLoc(), inst, "val ", *val,
                  " dif ", *dif, " old ", *old);
      return addedSelects;
    }
    llvm::errs() << " IllegalAddingType val: " << *val << " dif: " << *dif
                 << " old: " << *old << "\n";
    llvm_unreachable("IllegalAddingType");
  }

  assert(dif->getType() == old->getType());
  Value *res = nullptr;

  // A value can hold numbers of other types than its own, such as a struct of
  // a half and a float that is passed as <4 x half>, or hold them elsewhere
  // than its elements, as a packed struct does. Not if its adjoint is kept in
  // doubles (`wideAdjoints`): those are all floats.
  auto &DL = oldFunc->getParent()->getDataLayout();
  std::optional<size_t> start;
  if (!wideAdjoints.count(val))
    start = offsetOfPart(*this, val, idxs, old->getType());
  if (start) {
    bool isInteger = old->getType()->isIntOrIntVectorTy();
    unsigned bits = DL.getTypeSizeInBits(old->getType());
    auto numbers = TR.numbersIn(val, *start, *start + (bits + 7) / 8);
    Type *usual = isInteger
                      ? (numbers.empty() ? nullptr : numbers.front().second)
                      : old->getType()->getScalarType();
    // Whether the value is not only a row of numbers of the usual type.
    bool mixed = false, cut = false;
    for (auto [at, FT] : numbers) {
      unsigned size = DL.getTypeSizeInBits(FT);
      cut |= at < *start || at * 8 + size > *start * 8 + bits;
      mixed |= FT != usual || (at > *start && (at - *start) * 8 % size != 0);
    }
    if (mixed && (cut || mask)) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Cannot add to a part of a number, or to a part of a vector with "
            "numbers of several types: "
         << *val << "\n";
      EmitNoTypeError(ss.str(), *val, BuilderM.getCurrentDebugLocation(), this,
                      BuilderM);
      return addedSelects;
    }
    if (mixed) {
      Type *whole = BuilderM.getIntNTy(bits);
      Value *oldBits = BuilderM.CreateBitCast(old, whole);
      Value *difBits = BuilderM.CreateBitCast(dif, whole);
      Value *sum = BuilderM.CreateOr(oldBits, difBits);
      auto add = [&](size_t at, Type *FT, bool known) {
        unsigned size = DL.getTypeSizeInBits(FT);
        unsigned shift = (at - *start) * 8;
        if (DL.isBigEndian())
          shift = bits - shift - size;
        Type *part = BuilderM.getIntNTy(size);
        Value *a =
            BuilderM.CreateTrunc(BuilderM.CreateLShr(oldBits, shift), part);
        Value *b =
            BuilderM.CreateTrunc(BuilderM.CreateLShr(difBits, shift), part);
        Value *added = BuilderM.CreateBitCast(
            faddForNeg(BuilderM.CreateBitCast(a, FT),
                       BuilderM.CreateBitCast(b, FT), true),
            part);
        if (!known) {
          Value *zero = Constant::getNullValue(part);
          Value *single = BuilderM.CreateOr(BuilderM.CreateICmpEQ(a, zero),
                                            BuilderM.CreateICmpEQ(b, zero));
          added = BuilderM.CreateSelect(single, BuilderM.CreateOr(a, b), added);
        }
        added = BuilderM.CreateShl(BuilderM.CreateZExt(added, whole), shift);
        auto others = ~APInt::getBitsSet(bits, shift, shift + size);
        sum = BuilderM.CreateOr(
            BuilderM.CreateAnd(sum, ConstantInt::get(whole, others)), added);
      };
      for (auto [at, FT] : numbers)
        add(at, FT, true);
      // Type analysis may not know all numbers. Where it knows none, a single
      // contribution keeps its bits, and two are added in the usual type.
      size_t step = (DL.getTypeSizeInBits(usual) + 7) / 8;
      for (size_t i = *start; i + step <= *start + bits / 8; i += step)
        if (llvm::none_of(numbers, [&](std::pair<size_t, Type *> number) {
              return number.first < i + step &&
                     i < number.first +
                             (DL.getTypeSizeInBits(number.second) + 7) / 8;
            }))
          add(i, usual, false);
      BuilderM.CreateStore(BuilderM.CreateBitCast(sum, old->getType()), ptr);
      return addedSelects;
    }
    if (isInteger && usual && !cut)
      addingType = usual;
  }

  if (old->getType()->isIntOrIntVectorTy() || old->getType()->isPointerTy()) {
    if (!addingType) {
      if (looseTypeAnalysis) {
        if (old->getType()->isIntegerTy(64))
          addingType = Type::getDoubleTy(old->getContext());
        else if (old->getType()->isIntegerTy(32))
          addingType = Type::getFloatTy(old->getContext());
      }
    }
    // An integer has no derivative. As an argument of a function that is called
    // through a pointer it can still have a place for one.
    // With several directions the first index selects a lane, not a
    // component of the argument. Keep the check for whole arguments only.
    // The type of a wider integer does not tell of a number inside of it, and
    // that of an argument may only be what the caller was told.
    if (!addingType && isa<Argument>(val) && val->getType()->isIntegerTy() &&
        val->getType()->getIntegerBitWidth() <= 64 &&
        (idxs.empty() || (getWidth() > 1 && idxs.size() == 1)) &&
        TR.query(val)[{-1}] == BaseType::Integer) {
      SmallPtrSet<Value *, 8> seen;
      if (!isReadAsNumber(val, seen))
        return addedSelects;
    }
    if (!addingType) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Cannot deduce adding type of: " << *val << "\n";
      ss << " + idxs {";
      for (auto idx : idxs)
        ss << *idx << ",";
      ss << "}\n";
      // Report this at the location of the builder, which is that of the
      // instruction being differentiated: it is what requires the add, rather
      // than the value whose type is unknown.
      EmitNoTypeError(ss.str(), *val, BuilderM.getCurrentDebugLocation(), this,
                      BuilderM);
      return addedSelects;
    }
    assert(addingType);
    assert(addingType->isFPOrFPVectorTy());

    auto oldBitSize =
        oldFunc->getParent()->getDataLayout().getTypeSizeInBits(old->getType());
    auto newBitSize =
        oldFunc->getParent()->getDataLayout().getTypeSizeInBits(addingType);

    if (oldBitSize == newBitSize) {
    } else if (oldBitSize > newBitSize && oldBitSize % newBitSize == 0) {
      if (!addingType->isVectorTy())
        addingType =
            VectorType::get(addingType, oldBitSize / newBitSize, false);
    } else {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Illegal intermediate when adding to: " << *val
         << " with addingType: " << *addingType << "\n"
         << " old: " << *old << " dif: " << *dif << "\n"
         << " oldBitSize: " << oldBitSize << " newBitSize: " << newBitSize
         << "\n";
      EmitNoTypeError(ss.str(), *val, BuilderM.getCurrentDebugLocation(), this,
                      BuilderM);
      return addedSelects;
    }

    Value *bcold = old;
    Value *bcdif = dif;
    Type *intTy = nullptr;
    if (old->getType()->isPointerTy()) {
      auto &DL = oldFunc->getParent()->getDataLayout();
      intTy = Type::getIntNTy(old->getContext(), DL.getPointerSizeInBits());
      bcold = BuilderM.CreatePtrToInt(bcold, intTy);
      bcdif = BuilderM.CreatePtrToInt(bcdif, intTy);
    } else {
      intTy = old->getType();
    }

    bcold = BuilderM.CreateBitCast(bcold, addingType);
    bcdif = BuilderM.CreateBitCast(bcdif, addingType);

    res = faddForSelect(bcold, bcdif);
    if (SelectInst *select = dyn_cast<SelectInst>(res)) {
      assert(addedSelects.back() == select);
      addedSelects.erase(addedSelects.end() - 1);

      Value *tval = BuilderM.CreateBitCast(select->getTrueValue(), intTy);
      Value *fval = BuilderM.CreateBitCast(select->getFalseValue(), intTy);
      if (old->getType()->isPointerTy()) {
        tval = BuilderM.CreateIntToPtr(tval, old->getType());
        fval = BuilderM.CreateIntToPtr(fval, old->getType());
      }
      res = BuilderM.CreateSelect(select->getCondition(), tval, fval);
      assert(select->getNumUses() == 0);
    } else {
      res = BuilderM.CreateBitCast(res, intTy);
      if (old->getType()->isPointerTy())
        res = BuilderM.CreateIntToPtr(res, old->getType());
    }
    if (!mask) {
      BuilderM.CreateStore(res, ptr);
      // store->setAlignment(align);
    } else {
      Type *tys[] = {res->getType(), ptr->getType()};
      auto F = getIntrinsicDeclaration(oldFunc->getParent(),
                                       Intrinsic::masked_store, tys);
      auto align = cast<AllocaInst>(ptr)->getAlign().value();
      assert(align);
      Value *alignv =
          ConstantInt::get(Type::getInt32Ty(mask->getContext()), align);
      Value *args[] = {res, ptr, alignv, mask};
      BuilderM.CreateCall(F, args);
    }
    return addedSelects;
  } else if (old->getType()->isFPOrFPVectorTy()) {
    // TODO consider adding type
    res = faddForSelect(old, dif);

    if (!mask) {
      BuilderM.CreateStore(res, ptr);
      // store->setAlignment(align);
    } else {
      Type *tys[] = {res->getType(), ptr->getType()};
      auto F = getIntrinsicDeclaration(oldFunc->getParent(),
                                       Intrinsic::masked_store, tys);
      auto align = cast<AllocaInst>(ptr)->getAlign().value();
      assert(align);
      Value *alignv =
          ConstantInt::get(Type::getInt32Ty(mask->getContext()), align);
      Value *args[] = {res, ptr, alignv, mask};
      BuilderM.CreateCall(F, args);
    }
    return addedSelects;
  } else if (auto st = dyn_cast<StructType>(old->getType())) {
    assert(!mask);
    if (mask)
      llvm_unreachable("cannot handle recursive addToDiffe with mask");
    for (unsigned i = 0; i < st->getNumElements(); ++i) {
      // TODO pass in full type tree here and recurse into tree.
      if (st->getElementType(i)->isPointerTy())
        continue;
      if (st->getElementType(i)->isIntegerTy(8) ||
          st->getElementType(i)->isIntegerTy(1))
        continue;
      Value *v = ConstantInt::get(Type::getInt32Ty(st->getContext()), i);
      SmallVector<Value *, 2> idx2(idxs.begin(), idxs.end());
      idx2.push_back(v);
      // FIXME: reconsider if passing a nullptr is correct here.
      auto selects = addToDiffe(val, extractMeta(BuilderM, dif, i), BuilderM,
                                nullptr, idx2);
      for (auto select : selects) {
        addedSelects.push_back(select);
      }
    }
    return addedSelects;
  } else if (auto at = dyn_cast<ArrayType>(old->getType())) {
    assert(!mask);
    if (mask)
      llvm_unreachable("cannot handle recursive addToDiffe with mask");
    if (at->getElementType()->isPointerTy())
      return addedSelects;
    for (unsigned i = 0; i < at->getNumElements(); ++i) {
      // TODO pass in full type tree here and recurse into tree.
      Value *v = ConstantInt::get(Type::getInt32Ty(at->getContext()), i);
      SmallVector<Value *, 2> idx2(idxs.begin(), idxs.end());
      idx2.push_back(v);
      auto selects = addToDiffe(val, extractMeta(BuilderM, dif, i), BuilderM,
                                addingType, idx2);
      for (auto select : selects) {
        addedSelects.push_back(select);
      }
    }
    return addedSelects;
  } else {
    llvm::errs() << " idx: {";
    for (auto i : idxs)
      llvm::errs() << *i << ", ";
    llvm::errs() << "}\n";
    if (addingType)
      llvm::errs() << " addingType: " << *addingType << "\n";
    else
      llvm::errs() << " addingType: null\n";
    llvm::errs() << " oldType:" << *old->getType() << " old:" << *old << "\n";
    llvm_unreachable("unknown type to add to diffe");
    exit(1);
  }
}

void DiffeGradientUtils::setDiffe(Value *val, Value *toset,
                                  IRBuilder<> &BuilderM) {
#ifndef NDEBUG
  if (auto arg = dyn_cast<Argument>(val))
    assert(arg->getParent() == oldFunc);
  if (auto inst = dyn_cast<Instruction>(val))
    assert(inst->getParent()->getParent() == oldFunc);
  if (isConstantValue(val)) {
    llvm::errs() << *newFunc << "\n";
    llvm::errs() << *val << "\n";
  }
  assert(!isConstantValue(val));
#endif
  toset = SanitizeDerivatives(val, toset, BuilderM);
  if (mode == DerivativeMode::ForwardMode ||
      mode == DerivativeMode::ForwardModeSplit ||
      mode == DerivativeMode::ForwardModeError) {
    assert(getShadowType(val->getType()) == toset->getType());
    auto found = invertedPointers.find(val);
    assert(found != invertedPointers.end());
    auto placeholder0 = &*found->second;
    auto placeholder = cast<PHINode>(placeholder0);
    invertedPointers.erase(found);
    replaceAWithB(placeholder, toset);
    placeholder->replaceAllUsesWith(toset);
    erase(placeholder);
    invertedPointers.insert(
        std::make_pair((const Value *)val, InvertedPointerVH(this, toset)));
    return;
  }
  auto *tostore = getDifferential(val);
  if (wideAdjoints.count(val))
    toset = castAdjoint(*this, BuilderM, toset, tostore->getAllocatedType(),
                        val->getType());
#if LLVM_VERSION_MAJOR < 17
  if (toset->getContext().supportsTypedPointers()) {
    if (toset->getType() != tostore->getType()->getPointerElementType()) {
      llvm::errs() << "toset:" << *toset << "\n";
      llvm::errs() << "tostore:" << *tostore << "\n";
    }
    assert(toset->getType() == tostore->getType()->getPointerElementType());
  }
#endif
  BuilderM.CreateStore(toset, tostore);
}

CallInst *DiffeGradientUtils::freeCache(BasicBlock *forwardPreheader,
                                        const SubLimitType &sublimits, int i,
                                        AllocaInst *alloc, llvm::Type *T,
                                        ConstantInt *byteSizeOfType,
                                        Value *storeInto, MDNode *InvariantMD,
                                        Type *packedType,
                                        ArrayRef<AllocaInst *> localBuffers) {
  // Split Forward runs in the order of the program and has no reverse blocks.
  // It is done with the cache where it leaves the loop, and `storeInto`, which
  // is computed before the loop, still holds the cache's address there.
  if (reverseBlocks.empty()) {
    CallInst *last = nullptr;
    const auto &exits = sublimits[i].second.back().first.exitBlocks;
    for (auto &BB : *newFunc) {
      if (!exits.count(&BB))
        continue;
      auto at = BB.getFirstInsertionPt();
      if (at == BB.end())
        continue;
      IRBuilder<> tbuild(&BB, at);
      tbuild.setFastMathFlags(getFast());
      if (last)
        last->setMetadata(
            "enzyme_cache_free",
            MDNode::get(last->getContext(),
                        {MDNode::getDistinct(
                            last->getContext(),
                            {ConstantAsMetadata::get(
                                ConstantInt::getFalse(last->getContext()))})}));
      last = freeCacheAt(tbuild, storeInto, i, alloc, T, byteSizeOfType,
                         InvariantMD, packedType, localBuffers);
    }
    return last;
  }
  assert(reverseBlocks.find(forwardPreheader) != reverseBlocks.end());
  assert(reverseBlocks[forwardPreheader].size());
  IRBuilder<> tbuild(reverseBlocks[forwardPreheader].back());
  tbuild.setFastMathFlags(getFast());

  // ensure we are before the terminator if it exists
  if (hasTerminator(tbuild.GetInsertBlock())) {
    tbuild.SetInsertPoint(tbuild.GetInsertBlock()->getTerminator());
  }

  ValueToValueMapTy antimap;
  for (int j = sublimits.size() - 1; j >= i; j--) {
    auto &innercontainedloops = sublimits[j].second;
    for (auto riter = innercontainedloops.rbegin(),
              rend = innercontainedloops.rend();
         riter != rend; ++riter) {
      const auto &idx = riter->first;
      if (idx.var) {
        antimap[idx.var] =
            tbuild.CreateLoad(idx.var->getType(), idx.antivaralloc);
      }
    }
  }

  Value *metaforfree = unwrapM(storeInto, tbuild, antimap,
                               UnwrapMode::AttemptFullUnwrapWithLookup);

  return freeCacheAt(tbuild, metaforfree, i, alloc, T, byteSizeOfType,
                     InvariantMD, packedType, localBuffers);
}

CallInst *DiffeGradientUtils::freeCacheAt(IRBuilder<> &tbuild,
                                          Value *metaforfree, int i,
                                          AllocaInst *alloc, llvm::Type *T,
                                          ConstantInt *byteSizeOfType,
                                          MDNode *InvariantMD, Type *packedType,
                                          ArrayRef<AllocaInst *> localBuffers) {
#if LLVM_VERSION_MAJOR < 17
  if (metaforfree->getContext().supportsTypedPointers()) {
    assert(T == metaforfree->getType()->getPointerElementType());
  }
#endif

  LoadInst *forfree = cast<LoadInst>(tbuild.CreateLoad(T, metaforfree));
  setInvariantGroup(forfree, InvariantMD);
  forfree->setMetadata(LLVMContext::MD_dereferenceable,
                       MDNode::get(forfree->getContext(),
                                   ArrayRef<Metadata *>(ConstantAsMetadata::get(
                                       byteSizeOfType))));
  forfree->setName("forfree");
  unsigned align = getCacheAlignment(
      (unsigned)newFunc->getParent()->getDataLayout().getPointerSize());
  forfree->setAlignment(Align(align));

  for (int level = 0; packedType && level < i; ++level) {
    Value *buffer;
    if (localBuffers.empty()) {
      auto header =
          tbuild.CreateInBoundsGEP(packedType, forfree, tbuild.getInt64(level));
      buffer = tbuild.CreateLoad(packedType, header);
    } else {
      auto slot = localBuffers[level];
      buffer = tbuild.CreateLoad(slot->getAllocatedType(), slot);
    }
    if (auto ci = CreateDealloc(tbuild, buffer)) {
      // A nest containing no rows never grows its initially null buffer.
      ci->removeParamAttr(0, Attribute::NonNull);
      auto ident = MDNode::getDistinct(
          ci->getContext(),
          {ConstantAsMetadata::get(ConstantInt::getFalse(ci->getContext()))});
      ci->setMetadata("enzyme_cache_free",
                      MDNode::get(ci->getContext(), {ident}));
      scopeFrees[alloc].insert(ci);
    }
  }
  CallInst *ci = CreateDealloc(tbuild, forfree);
  if (ci) {
    if (newFunc->getSubprogram())
      ci->setDebugLoc(DILocation::get(newFunc->getContext(), 0, 0,
                                      newFunc->getSubprogram(), 0));
    scopeFrees[alloc].insert(ci);
  }
  return ci;
}

void DiffeGradientUtils::addToInvertedPtrDiffe(Instruction *orig,
                                               Value *origVal, Type *addingType,
                                               unsigned start, unsigned size,
                                               Value *origptr, Value *dif,
                                               IRBuilder<> &BuilderM,
                                               MaybeAlign align, Value *mask) {
  auto &DL = oldFunc->getParent()->getDataLayout();

  auto addingSize = (DL.getTypeSizeInBits(addingType) + 1) / 8;
  if (addingSize != size) {
    assert(size > addingSize);
    addingType =
        VectorType::get(addingType, size / addingSize, /*isScalable*/ false);
    size = (size / addingSize) * addingSize;
  }

  Value *ptr;

  switch (mode) {
  case DerivativeMode::ForwardModeSplit:
  case DerivativeMode::ForwardMode:
  case DerivativeMode::ForwardModeError:
    ptr = invertPointerM(origptr, BuilderM);
    break;
  case DerivativeMode::ReverseModePrimal:
    assert(false && "Invalid derivative mode (ReverseModePrimal)");
    break;
  case DerivativeMode::ReverseModeGradient:
  case DerivativeMode::ReverseModeCombined:
    ptr = lookupM(invertPointerM(origptr, BuilderM), BuilderM);
    break;
  }

  bool needsCast = false;
#if LLVM_VERSION_MAJOR < 17
  if (isa<PointerType>(origptr->getType()) &&
      origptr->getContext().supportsTypedPointers()) {
    needsCast = origptr->getType()->getPointerElementType() != addingType;
  }
#endif

  assert(ptr);
  if (start != 0 || needsCast || !isa<PointerType>(origptr->getType())) {
    auto rule = [&](Value *ptr) {
      if (!isa<PointerType>(origptr->getType())) {
        ptr = BuilderM.CreateIntToPtr(ptr, getUnqual(addingType));
      }
      if (start != 0) {
        auto i8 = Type::getInt8Ty(ptr->getContext());
        ptr = BuilderM.CreatePointerCast(
            ptr, getPointerType(
                     i8, cast<PointerType>(ptr->getType())->getAddressSpace()));
        auto off = ConstantInt::get(Type::getInt64Ty(ptr->getContext()), start);
        ptr = BuilderM.CreateInBoundsGEP(i8, ptr, off);
      }
      if (needsCast) {
        ptr = BuilderM.CreatePointerCast(
            ptr, getPointerType(
                     addingType,
                     cast<PointerType>(ptr->getType())->getAddressSpace()));
      }
      return ptr;
    };
    ptr = applyChainRule(
        getPointerType(
            addingType,
            isa<PointerType>(origptr->getType())
                ? cast<PointerType>(origptr->getType())->getAddressSpace()
                : 0),
        BuilderM, rule, ptr);
  }

  if (getWidth() == 1)
    needsCast = dif->getType() != addingType;
  else if (auto AT = cast<ArrayType>(dif->getType()))
    needsCast = AT->getElementType() != addingType;
  else
    needsCast =
        cast<VectorType>(dif->getType())->getElementType() != addingType;

  if (start != 0 || needsCast) {
    auto rule = [&](Value *dif) {
      if (start != 0) {
        IRBuilder<> A(inversionAllocs);
        auto i8 = Type::getInt8Ty(ptr->getContext());
        auto prevSize = (DL.getTypeSizeInBits(dif->getType()) + 1) / 8;
        Type *tys[] = {ArrayType::get(i8, start), addingType,
                       ArrayType::get(i8, prevSize - start - size)};
        auto ST = StructType::get(i8->getContext(), tys, /*isPacked*/ true);
        auto Al = A.CreateAlloca(ST, nullptr, "gep.alloca");
        auto SI = BuilderM.CreateStore(
            dif, BuilderM.CreatePointerCast(Al, getUnqual(dif->getType())));
        if (align) {
          Al->setAlignment(*align);
          SI->setAlignment(*align);
        }
        Value *idxs[] = {
            ConstantInt::get(Type::getInt64Ty(ptr->getContext()), 0),
            ConstantInt::get(Type::getInt32Ty(ptr->getContext()), 1)};

        auto difp = BuilderM.CreateInBoundsGEP(ST, Al, idxs, "gep.ptr");
        auto LI = BuilderM.CreateLoad(addingType, difp, "gep.load");
        LI->setAlignment(commonAlignment(Al->getAlign(), start));
        dif = LI;
      }
      if (dif->getType() != addingType) {
        auto difSize = (DL.getTypeSizeInBits(dif->getType()) + 1) / 8;
        if (difSize < size) {
          llvm::errs() << " ds: " << difSize << " as: " << size << "\n";
          llvm::errs() << " dif: " << *dif << " adding: " << *addingType
                       << "\n";
        }
        assert(difSize >= size);
        if (CastInst::castIsValid(Instruction::CastOps::BitCast, dif,
                                  addingType))
          dif = BuilderM.CreateBitCast(dif, addingType);
        else {
          IRBuilder<> A(inversionAllocs);
          auto Al = A.CreateAlloca(dif->getType(), nullptr, "cast.alloca");
          BuilderM.CreateStore(dif, Al);
          auto LI = BuilderM.CreateLoad(
              addingType, BuilderM.CreatePointerCast(Al, getUnqual(addingType)),
              "cast.load");
          LI->setAlignment(Al->getAlign());
          dif = LI;
        }
      }
      return dif;
    };
    dif = applyChainRule(addingType, BuilderM, rule, dif);
  }

  auto TmpOrig = getBaseObject(origptr);

  // atomics
  bool Atomic = isAtomic(origptr);
  auto TT = llvm::Triple(newFunc->getParent()->getTargetTriple());
  auto Arch = TT.getArch();
  // No need to do atomic on local memory for CUDA since it can't be raced
  // upon
  if (isa<AllocaInst>(TmpOrig) && isGPUArch(TT)) {
    Atomic = false;
  }
  // Moreover no need to do atomic on local shadows regardless since they are
  // not captured/escaping and created in this function. This assumes that
  // all additional parallelism in this function is outlined.
  if (backwardsOnlyShadows.find(TmpOrig) != backwardsOnlyShadows.end())
    Atomic = false;
  if (Atomic && elementwiseReadForContext(orig, origptr))
    Atomic = false;

  if (Atomic) {
    // For amd_target constant AS is 4 and if the primal is in it we need to
    // cast the derivative value to AS 1
    if (Arch == Triple::amd_target &&
        cast<PointerType>(origptr->getType())->getAddressSpace() == 4) {
      auto rule = [&](Value *ptr) {
        return BuilderM.CreateAddrSpaceCast(ptr, getPointerType(addingType, 1));
      };
      ptr = applyChainRule(getPointerType(addingType, 1), BuilderM, rule, ptr);
    }

    if (mask) {
      std::string s;
      llvm::raw_string_ostream ss(s);
      ss << "Unimplemented masked atomic fadd for ptr:" << *ptr
         << " dif:" << *dif << " mask: " << *mask << " orig: " << *orig << "\n";
      if (CustomErrorHandler) {
        LLVMBuilderRef BR = startCallbackBuilder(BuilderM);
        CustomErrorHandler(ss.str().c_str(), wrap(orig),
                           ErrorType::NoDerivative, this, nullptr, BR);
        finishCallbackBuilder(BR, BuilderM);
        return;
      } else {
        EmitFailure("NoDerivative", orig->getDebugLoc(), orig, ss.str());
        return;
      }
    }

    /*
     while (auto ASC = dyn_cast<AddrSpaceCastInst>(ptr)) {
     ptr = ASC->getOperand(0);
     }
     while (auto ASC = dyn_cast<ConstantExpr>(ptr)) {
     if (!ASC->isCast()) break;
     if (ASC->getOpcode() != Instruction::AddrSpaceCast) break;
     ptr = ASC->getOperand(0);
     }
     */
    AtomicRMWInst::BinOp op = AtomicRMWInst::FAdd;
    auto syncScope = getAtomicSyncScope(*newFunc->getParent());
    if (auto vt = dyn_cast<VectorType>(addingType)) {
      assert(!vt->getElementCount().isScalable());
      size_t numElems = vt->getElementCount().getKnownMinValue();
      auto rule = [&](Value *dif, Value *ptr) {
        for (size_t i = 0; i < numElems; ++i) {
          auto vdif = BuilderM.CreateExtractElement(dif, i);
          vdif = SanitizeDerivatives(orig, vdif, BuilderM);
          Value *Idxs[] = {
              ConstantInt::get(Type::getInt64Ty(vt->getContext()), 0),
              ConstantInt::get(Type::getInt32Ty(vt->getContext()), i)};
          auto vptr = BuilderM.CreateGEP(addingType, ptr, Idxs);
          MaybeAlign alignv = align;
          if (alignv) {
            if (start != 0) {
              // todo make better alignment calculation
              assert((*alignv).value() != 0);
              if (start % (*alignv).value() != 0) {
                alignv = Align(1);
              }
            }
          }
          BuilderM.CreateAtomicRMW(op, vptr, vdif, alignv,
                                   AtomicOrdering::Monotonic, syncScope);
        }
      };
      applyChainRule(BuilderM, rule, dif, ptr);
    } else {
      auto rule = [&](Value *dif, Value *ptr) {
        dif = SanitizeDerivatives(orig, dif, BuilderM);
        MaybeAlign alignv = align;
        if (alignv) {
          if (start != 0) {
            // todo make better alignment calculation
            assert((*alignv).value() != 0);
            if (start % (*alignv).value() != 0) {
              alignv = Align(1);
            }
          }
        }
        BuilderM.CreateAtomicRMW(op, ptr, dif, alignv,
                                 AtomicOrdering::Monotonic, syncScope);
      };
      applyChainRule(BuilderM, rule, dif, ptr);
    }
    return;
  }

  if (!mask) {

    size_t idx = 0;
    auto rule = [&](Value *ptr, Value *dif) {
      auto LI = BuilderM.CreateLoad(addingType, ptr);

      Value *res = BuilderM.CreateFAdd(LI, dif);
      res = SanitizeDerivatives(orig, res, BuilderM);
      StoreInst *st = BuilderM.CreateStore(res, ptr);

      SmallVector<Metadata *, 1> scopeMD = {
          getDerivativeAliasScope(origptr, idx)};
      if (auto origValI = dyn_cast_or_null<Instruction>(origVal))
        if (auto MD = origValI->getMetadata(LLVMContext::MD_alias_scope)) {
          auto MDN = cast<MDNode>(MD);
          for (auto &o : MDN->operands())
            scopeMD.push_back(o);
        }
      auto scope = MDNode::get(LI->getContext(), scopeMD);
      LI->setMetadata(LLVMContext::MD_alias_scope, scope);
      st->setMetadata(LLVMContext::MD_alias_scope, scope);

      SmallVector<Metadata *, 1> MDs;
      for (ssize_t j = -1; j < getWidth(); j++) {
        if (j != (ssize_t)idx)
          MDs.push_back(getDerivativeAliasScope(origptr, j));
      }
      if (auto origValI = dyn_cast_or_null<Instruction>(origVal))
        if (auto MD = origValI->getMetadata(LLVMContext::MD_noalias)) {
          auto MDN = cast<MDNode>(MD);
          for (auto &o : MDN->operands())
            MDs.push_back(o);
        }
      idx++;
      auto noscope = MDNode::get(ptr->getContext(), MDs);
      LI->setMetadata(LLVMContext::MD_noalias, noscope);
      st->setMetadata(LLVMContext::MD_noalias, noscope);

      if (origVal && isa<Instruction>(origVal) && start == 0 &&
          size == (DL.getTypeSizeInBits(origVal->getType()) + 7) / 8) {
        auto origValI = cast<Instruction>(origVal);
        LI->copyMetadata(*origValI, MD_ToCopy);
        unsigned int StoreData[] = {LLVMContext::MD_tbaa,
                                    LLVMContext::MD_tbaa_struct};
        for (auto MD : StoreData)
          st->setMetadata(MD, origValI->getMetadata(MD));
      }

      LI->setDebugLoc(getNewFromOriginal(orig->getDebugLoc()));
      st->setDebugLoc(getNewFromOriginal(orig->getDebugLoc()));

      if (align) {
        auto alignv = align ? (*align).value() : 0;
        if (alignv != 0) {
          if (start != 0) {
            // todo make better alignment calculation
            if (start % alignv != 0) {
              alignv = 1;
            }
          }

          LI->setAlignment(Align(alignv));
          st->setAlignment(Align(alignv));
        }
      }
    };
    applyChainRule(BuilderM, rule, ptr, dif);
  } else {
    Type *tys[] = {addingType, origptr->getType()};
    auto LF = getIntrinsicDeclaration(oldFunc->getParent(),
                                      Intrinsic::masked_load, tys);
    auto SF = getIntrinsicDeclaration(oldFunc->getParent(),
                                      Intrinsic::masked_store, tys);
    unsigned aligni = align ? align->value() : 0;

    if (aligni != 0)
      if (start != 0) {
        // todo make better alignment calculation
        if (start % aligni != 0) {
          aligni = 1;
        }
      }
    Value *alignv =
        ConstantInt::get(Type::getInt32Ty(mask->getContext()), aligni);
    auto rule = [&](Value *ptr, Value *dif) {
      Value *largs[] = {ptr, alignv, mask,
                        Constant::getNullValue(dif->getType())};
      Value *LI = BuilderM.CreateCall(LF, largs);
      Value *res = BuilderM.CreateFAdd(LI, dif);
      res = SanitizeDerivatives(orig, res, BuilderM, mask);
      Value *sargs[] = {res, ptr, alignv, mask};
      BuilderM.CreateCall(SF, sargs);
    };
    applyChainRule(BuilderM, rule, ptr, dif);
  }
}

void DiffeGradientUtils::addToInvertedPtrDiffe(
    llvm::Instruction *orig, llvm::Value *origVal, TypeTree vd,
    unsigned LoadSize, llvm::Value *origptr, llvm::Value *prediff,
    llvm::IRBuilder<> &Builder2, MaybeAlign alignment, llvm::Value *premask)

{

  unsigned start = 0;
  unsigned size = LoadSize;

  assert(prediff);

  const DataLayout &DL = oldFunc->getParent()->getDataLayout();
  BasicBlock *merge = nullptr;

  while (1) {
    unsigned nextStart = size;

    ConcreteType dt = vd[{-1}];
    for (size_t i = start; i < size;) {
      ConcreteType next = vd[{(int)i}];
      if (i == start && next == BaseType::Anything) {
        dt = next;
        ++i;
        continue;
      }
      bool Legal = true;
      ConcreteType tmp = dt;
      tmp.checkedOrIn(next, /*PointerIntSame*/ true, Legal);
      // Prevent fusion of {Anything, non-Anything} so Anything does not
      // overwrite a known Float type in checkedOrIn.
      if ((dt == BaseType::Anything &&
           (next != BaseType::Anything && next.isKnown())) ||
          (next == BaseType::Anything &&
           (dt != BaseType::Anything && dt.isKnown())))
        Legal = false;
      if (!Legal) {
        nextStart = i;
        break;
      }
      if (Type *flt = next.isFloat()) {
        size_t bytes = DL.getTypeSizeInBits(flt) / 8;
        // Bytes of unknown type before a number are taken for numbers like it.
        // Those that are no whole number are a part of their own. Otherwise
        // the number would be added at another place than its own.
        if (!dt.isKnown() && (i - start) % bytes != 0) {
          nextStart = start + (i - start) % bytes;
          break;
        }
        i += bytes;
      } else if (next == BaseType::Pointer)
        i += DL.getPointerSizeInBits() / 8;
      else
        ++i;
      dt = tmp;
    }
    Type *isfloat = dt.isFloat();
    // The same for those behind the last whole number. A struct may have
    // padding there.
    if (isfloat && origVal && origVal->getType()->isIntOrIntVectorTy()) {
      unsigned bytes = DL.getTypeSizeInBits(isfloat) / 8;
      if (nextStart - start > bytes)
        nextStart -= (nextStart - start) % bytes;
    }
    if (!dt.isKnown() && nextStart - start != size) {
      if (premask) {
        std::string s;
        llvm::raw_string_ostream ss(s);
        ss << "Cannot deduce type of a part of " << *orig;
        EmitNoTypeError(ss.str(), *orig, orig->getDebugLoc(), this, Builder2);
        break;
      }
      // One byte cannot hold a number.
      if (nextStart - start > 1) {
        isfloat = (nextStart - start) % 4 == 0
                      ? Type::getFloatTy(orig->getContext())
                      : Type::getHalfTy(orig->getContext());
        EmitWarningAlways("CannotDeduceType", *orig,
                          "Cannot deduce type of the bytes from ", start,
                          " to ", nextStart - 1, " of ", *orig, ", assumed ",
                          *isfloat);
      }
    } else if (!dt.isKnown()) {
      TR.dump();
      llvm::errs() << " vd:" << vd.str() << " start:" << start
                   << " size: " << size << " dt:" << dt.str() << "\n";
      assert(dt.isKnown());
    }

    if (isfloat) {

      if (origVal) {
        if (start == 0 && nextStart == LoadSize) {
          setDiffe(origVal,
                   Constant::getNullValue(getShadowType(origVal->getType())),
                   Builder2);
        } else {
          // The slot holds one derivative per direction, one behind the other.
          // Each has these bytes, and each must be cleared.
          Value *slot = getDifferential(origVal);
          auto AS = cast<PointerType>(slot->getType())->getAddressSpace();
          auto i8 = Type::getInt8Ty(slot->getContext());
          auto AT = ArrayType::get(i8, nextStart - start);
          uint64_t stride = DL.getTypeAllocSize(origVal->getType());
          for (unsigned i = 0; i < getWidth(); ++i) {
            Value *tostore = slot;
            if (uint64_t offset = i * stride + start) {
              tostore =
                  Builder2.CreatePointerCast(tostore, getPointerType(i8, AS));
              auto off = ConstantInt::get(Type::getInt64Ty(slot->getContext()),
                                          offset);
              tostore = Builder2.CreateInBoundsGEP(i8, tostore, off);
            }
            tostore =
                Builder2.CreatePointerCast(tostore, getPointerType(AT, AS));
            Builder2.CreateStore(Constant::getNullValue(AT), tostore);
          }
        }
      }

      if (!isConstantValue(origptr)) {
        auto basePtr = getBaseObject(origptr);
        assert(!isConstantValue(basePtr));
        // If runtime activity, first see if we can prove that the shadow/primal
        // are distinct statically as they are allocas/mallocs, if not compare
        // the pointers and conditionally execute.
        if ((!isa<AllocaInst>(basePtr) && !isAllocationCall(basePtr, TLI)) &&
            runtimeActivity && !merge) {
          Value *primal_val = lookupM(getNewFromOriginal(origptr), Builder2);
          Value *shadow_val =
              lookupM(invertPointerM(origptr, Builder2), Builder2);
          if (getWidth() != 1) {
            shadow_val = extractMeta(Builder2, shadow_val, 0);
          }
          Value *shadow = Builder2.CreateICmpNE(primal_val, shadow_val);

          BasicBlock *current = Builder2.GetInsertBlock();
          BasicBlock *conditional =
              addReverseBlock(current, current->getName() + "_active");
          merge = addReverseBlock(conditional, current->getName() + "_amerge");
          Builder2.CreateCondBr(shadow, conditional, merge);
          Builder2.SetInsertPoint(conditional);
        }
        // Masked partial type is unhanled.
        if (premask)
          assert(start == 0 && nextStart == LoadSize);
        addToInvertedPtrDiffe(orig, origVal, isfloat, start, nextStart - start,
                              origptr, prediff, Builder2, alignment, premask);
      }
    }

    if (nextStart == size)
      break;
    start = nextStart;
  }
  if (merge) {
    Builder2.CreateBr(merge);
    Builder2.SetInsertPoint(merge);
  }
}
