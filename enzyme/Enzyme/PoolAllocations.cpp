//===- PoolAllocations.cpp - Retained per-thread pool for derivative memory ==//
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
// The pool's runtime, emitted into a module whose derivatives use it, and the
// lowering of the marked allocation calls to it. See PoolAllocations.h.
//
// The runtime keeps, per thread, one free list per power-of-two size class and
// the number of bytes the lists hold. A request takes the head of the list of
// the smallest class that holds it, or a new block of the class size from
// malloc. A freed block joins the list of the largest class its usable size
// (malloc_usable_size) holds, unless its usable bytes would take the thread
// over its limit; then it goes to free. A listed block keeps the next block in
// its first word and its usable size in its second. Classes are powers of two
// because every allocator in use gives a block of 2^k bytes a usable size below
// 2^(k+1), so a block returns to the class it was taken for, and a repeated
// gradient finds every block it frees again. The lists of a thread are freed
// when it exits, through __cxa_thread_atexit_impl; where the C library does not
// provide it (it is a weak reference), the thread keeps no blocks.
//
//===----------------------------------------------------------------------===//

#include "PoolAllocations.h"
#include "Utils.h"

#include "llvm/IR/Constants.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Intrinsics.h"

#if LLVM_VERSION_MAJOR >= 16
#include "llvm/TargetParser/Triple.h"
#else
#include "llvm/ADT/Triple.h"
#endif

using namespace llvm;

// Off by default, as the tape arena is, so that the tests of the allocations
// it replaces keep them; a frontend that compiles derivatives to be run many
// times turns it on.
llvm::cl::opt<bool> EnzymePoolAllocations(
    "enzyme-pool-allocations", cl::init(false), cl::Hidden,
    cl::desc("Take the memory a derivative owns (caches, shadows, growing "
             "buffers, tape arena chunks) from a per-thread pool emitted into "
             "the module, which keeps freed blocks for the next gradient, "
             "instead of one malloc and free each"));

static llvm::cl::opt<unsigned long long> EnzymePoolThreadBytes(
    "enzyme-pool-thread-bytes", cl::init(64ull << 20), cl::Hidden,
    cl::desc("The most bytes of freed blocks the pool of "
             "-enzyme-pool-allocations keeps for one thread; a larger block "
             "never enters the pool"));

namespace {
constexpr unsigned PoolClasses = 64;
// The free lists, then the bytes they hold.
constexpr uint64_t PoolBytesOffset = PoolClasses * 8;
constexpr uint64_t PoolStateBytes = PoolBytesOffset + 8;
// The smallest class holds the link of a free list and the block's size.
constexpr uint64_t PoolMinBlock = 16;

constexpr const char *PoolMark = "enzyme_pool";
constexpr const char *PoolState = "__enzyme_pool1_state";
constexpr const char *PoolAlloc = "__enzyme_pool1_alloc";
constexpr const char *PoolCalloc = "__enzyme_pool1_calloc";
constexpr const char *PoolRealloc = "__enzyme_pool1_realloc";
constexpr const char *PoolFree = "__enzyme_pool1_free";
constexpr const char *PoolInit = "__enzyme_pool1_init";
constexpr const char *PoolRelease = "__enzyme_pool1_release";
constexpr const char *PoolFamily = "__enzyme_pool1";

uint64_t poolLimit() { return EnzymePoolThreadBytes; }

// The largest class a request is rounded up to, the largest power of two
// within the limit: a larger request is a block of its own size.
uint64_t poolMaxBlock() {
  uint64_t limit = poolLimit();
  if (limit < PoolMinBlock)
    return 0;
  uint64_t block = PoolMinBlock;
  while (block <= limit / 2)
    block <<= 1;
  return block;
}

// The class of poolMaxBlock: the largest list a request takes a block from.
uint64_t poolMaxClass() {
  uint64_t k = 0;
  for (uint64_t block = poolMaxBlock(); block > 1; block >>= 1)
    k++;
  return k;
}

struct PoolRuntime {
  Function *Alloc;
  Function *Calloc;
  Function *Realloc;
  Function *Free;
};

// A function of the runtime: an existing definition (a frontend may supply
// its own) is kept, a missing one is defined by the caller. Returns null when
// the module has a different function of that name.
Function *poolFunction(Module &M, StringRef Name, FunctionType *FT,
                       bool &Define) {
  if (auto *F = M.getFunction(Name)) {
    if (F->getFunctionType() != FT)
      return nullptr;
    Define = F->empty();
  } else {
    Define = true;
  }
  auto F = cast<Function>(M.getOrInsertFunction(Name, FT).getCallee());
  if (Define) {
    F->setLinkage(GlobalValue::LinkOnceODRLinkage);
    F->setVisibility(GlobalValue::HiddenVisibility);
    F->setComdat(M.getOrInsertComdat(Name));
    F->addFnAttr(Attribute::NoUnwind);
    // Keep the calls, so that the derivative's optimizations see allocation
    // calls, and the fast path is one copy.
    F->addFnAttr(Attribute::NoInline);
  }
  return F;
}

// What the optimizer knows of malloc and its relatives. The pool's state and
// the blocks it holds are its own, as malloc's are: only the pool's
// functions, which stay calls, touch them, so they count as inaccessible
// memory to the code that calls them.
void addAllocationAttributes(Function *F, bool Fresh, bool TakesPointer) {
  F->addFnAttr(Attribute::WillReturn);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesInaccessibleMemOrArgMem();
#else
  F->addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
  F->addFnAttr("alloc-family", PoolFamily);
  if (TakesPointer)
    F->addParamAttr(0, Attribute::AllocatedPointer);
  if (Fresh)
    F->addRetAttr(Attribute::NoAlias);
}

#if LLVM_VERSION_MAJOR >= 15
void addAllocKind(Function *F, AllocFnKind Kind) {
  AttrBuilder AB(F->getContext());
  AB.addAllocKindAttr(Kind);
  F->addFnAttrs(AB);
}
#endif

Value *statePointer(IRBuilder<> &B, GlobalVariable *State) {
  return B.CreateLoad(getInt8PtrTy(B.getContext()), State, "pool");
}

// Whether a loaded state is a pool: it is null before the thread's first
// free, and 1 where the thread keeps no blocks.
Value *isPool(IRBuilder<> &B, Value *S) {
  return B.CreateICmpUGT(B.CreatePtrToInt(S, B.getInt64Ty()), B.getInt64(1));
}

Value *noPool(LLVMContext &C) {
  return ConstantExpr::getIntToPtr(ConstantInt::get(Type::getInt64Ty(C), 1),
                                   getInt8PtrTy(C));
}

// The address of the free list of class K.
Value *listAddress(IRBuilder<> &B, Value *S, Value *K) {
  auto ptrTy = getInt8PtrTy(B.getContext());
  return B.CreateInBoundsGEP(ptrTy, B.CreatePointerCast(S, getUnqual(ptrTy)),
                             K);
}

Value *bytesAddress(IRBuilder<> &B, Value *S) {
  return B.CreatePointerCast(
      B.CreateInBoundsGEP(B.getInt8Ty(), S, B.getInt64(PoolBytesOffset)),
      getUnqual(B.getInt64Ty()));
}

// The address the link of a free block is kept at: its first word.
Value *linkAddress(IRBuilder<> &B, Value *Block) {
  return B.CreatePointerCast(Block, getUnqual(getInt8PtrTy(B.getContext())));
}

// The address a free block's usable size is kept at: its second word.
Value *sizeAddress(IRBuilder<> &B, Value *Block) {
  return B.CreatePointerCast(
      B.CreateInBoundsGEP(B.getInt8Ty(), Block, B.getInt64(8)),
      getUnqual(B.getInt64Ty()));
}

Value *ctlz(IRBuilder<> &B, Value *V) {
  auto &M = *B.GetInsertBlock()->getModule();
  return B.CreateCall(
      getIntrinsicDeclaration(&M, Intrinsic::ctlz, {B.getInt64Ty()}),
      {V, B.getTrue()});
}

void defineAlloc(Module &M, Function *F, GlobalVariable *State,
                 FunctionCallee Malloc) {
  auto &C = M.getContext();
  auto entry = BasicBlock::Create(C, "entry", F);
  auto sized = BasicBlock::Create(C, "class", F);
  auto look = BasicBlock::Create(C, "look", F);
  auto pop = BasicBlock::Create(C, "pop", F);
  auto fresh = BasicBlock::Create(C, "fresh", F);
  auto large = BasicBlock::Create(C, "large", F);
  IRBuilder<> B(entry);
  auto n = F->getArg(0);
  B.CreateCondBr(B.CreateICmpUGT(n, B.getInt64(poolMaxBlock())), large, sized);

  B.SetInsertPoint(sized);
  auto atLeast = B.CreateSelect(B.CreateICmpULE(n, B.getInt64(PoolMinBlock)),
                                B.getInt64(PoolMinBlock), n);
  auto k = B.CreateSub(B.getInt64(64),
                       ctlz(B, B.CreateSub(atLeast, B.getInt64(1))), "class");
  auto size = B.CreateShl(B.getInt64(1), k, "size");
  auto S = statePointer(B, State);
  B.CreateCondBr(isPool(B, S), look, fresh);

  B.SetInsertPoint(look);
  auto list = listAddress(B, S, k);
  auto head = B.CreateLoad(getInt8PtrTy(C), list, "head");
  B.CreateCondBr(B.CreateIsNull(head), fresh, pop);

  B.SetInsertPoint(pop);
  B.CreateStore(B.CreateLoad(getInt8PtrTy(C), linkAddress(B, head)), list);
  auto bytes = bytesAddress(B, S);
  B.CreateStore(B.CreateSub(B.CreateLoad(B.getInt64Ty(), bytes),
                            B.CreateLoad(B.getInt64Ty(), sizeAddress(B, head))),
                bytes);
  B.CreateRet(head);

  B.SetInsertPoint(fresh);
  B.CreateRet(B.CreateCall(Malloc, {size}));

  B.SetInsertPoint(large);
  B.CreateRet(B.CreateCall(Malloc, {n}));
}

void defineFree(Module &M, Function *F, GlobalVariable *State,
                FunctionCallee FreeF, FunctionCallee Usable, Function *Init) {
  auto &C = M.getContext();
  auto entry = BasicBlock::Create(C, "entry", F);
  auto sizedBB = BasicBlock::Create(C, "sized", F);
  auto classBB = BasicBlock::Create(C, "class", F);
  auto stateBB = BasicBlock::Create(C, "state", F);
  auto initBB = BasicBlock::Create(C, "init", F);
  auto checkBB = BasicBlock::Create(C, "check", F);
  auto roomBB = BasicBlock::Create(C, "room", F);
  auto pushBB = BasicBlock::Create(C, "push", F);
  auto release = BasicBlock::Create(C, "release", F);
  auto done = BasicBlock::Create(C, "done", F);
  IRBuilder<> B(entry);
  auto p = F->getArg(0);
  B.CreateCondBr(B.CreateIsNull(p), done, sizedBB);

  B.SetInsertPoint(sizedBB);
  auto usable = B.CreateCall(Usable, {p}, "usable");
  B.CreateCondBr(B.CreateICmpULT(usable, B.getInt64(PoolMinBlock)), release,
                 classBB);

  // A block above the largest class a request takes from would stay unused.
  B.SetInsertPoint(classBB);
  auto k = B.CreateSub(B.getInt64(63), ctlz(B, usable), "class");
  B.CreateCondBr(B.CreateOr(B.CreateICmpUGT(k, B.getInt64(poolMaxClass())),
                            B.CreateICmpUGT(usable, B.getInt64(poolLimit()))),
                 release, stateBB);

  B.SetInsertPoint(stateBB);
  auto S = statePointer(B, State);
  B.CreateCondBr(B.CreateIsNull(S), initBB, checkBB);

  B.SetInsertPoint(initBB);
  auto created = B.CreateCall(Init, {});
  B.CreateBr(checkBB);

  B.SetInsertPoint(checkBB);
  auto pool = B.CreatePHI(getInt8PtrTy(C), 2);
  pool->addIncoming(S, stateBB);
  pool->addIncoming(created, initBB);
  B.CreateCondBr(isPool(B, pool), roomBB, release);

  B.SetInsertPoint(roomBB);
  auto bytes = bytesAddress(B, pool);
  auto kept = B.CreateAdd(B.CreateLoad(B.getInt64Ty(), bytes), usable);
  B.CreateCondBr(B.CreateICmpUGT(kept, B.getInt64(poolLimit())), release,
                 pushBB);

  B.SetInsertPoint(pushBB);
  auto list = listAddress(B, pool, k);
  B.CreateStore(B.CreateLoad(getInt8PtrTy(C), list), linkAddress(B, p));
  B.CreateStore(usable, sizeAddress(B, p));
  B.CreateStore(p, list);
  B.CreateStore(kept, bytes);
  B.CreateRetVoid();

  B.SetInsertPoint(release);
  B.CreateCall(FreeF, {p});
  B.CreateRetVoid();

  B.SetInsertPoint(done);
  B.CreateRetVoid();
}

void defineRealloc(Module &M, Function *F, Function *Alloc, Function *FreeP,
                   FunctionCallee Usable) {
  auto &C = M.getContext();
  auto entry = BasicBlock::Create(C, "entry", F);
  auto fresh = BasicBlock::Create(C, "fresh", F);
  auto have = BasicBlock::Create(C, "have", F);
  auto same = BasicBlock::Create(C, "same", F);
  auto move = BasicBlock::Create(C, "move", F);
  auto copy = BasicBlock::Create(C, "copy", F);
  auto failed = BasicBlock::Create(C, "failed", F);
  IRBuilder<> B(entry);
  auto p = F->getArg(0);
  auto n = F->getArg(1);
  B.CreateCondBr(B.CreateIsNull(p), fresh, have);

  B.SetInsertPoint(fresh);
  B.CreateRet(B.CreateCall(Alloc, {n}));

  // A block that already holds the request stays, as realloc may keep it.
  B.SetInsertPoint(have);
  auto usable = B.CreateCall(Usable, {p}, "usable");
  B.CreateCondBr(B.CreateICmpULE(n, usable), same, move);

  B.SetInsertPoint(same);
  B.CreateRet(p);

  // Like realloc, a failed move leaves the block as it was.
  B.SetInsertPoint(move);
  auto q = B.CreateCall(Alloc, {n});
  B.CreateCondBr(B.CreateIsNull(q), failed, copy);

  B.SetInsertPoint(copy);
  B.CreateMemCpy(q, MaybeAlign(1), p, MaybeAlign(1), usable);
  B.CreateCall(FreeP, {p});
  B.CreateRet(q);

  B.SetInsertPoint(failed);
  B.CreateRet(ConstantPointerNull::get(getInt8PtrTy(C)));
}

void defineCalloc(Module &M, Function *F, Function *Alloc) {
  auto &C = M.getContext();
  auto entry = BasicBlock::Create(C, "entry", F);
  auto take = BasicBlock::Create(C, "take", F);
  auto zero = BasicBlock::Create(C, "zero", F);
  auto failed = BasicBlock::Create(C, "failed", F);
  IRBuilder<> B(entry);
  auto product =
      B.CreateCall(getIntrinsicDeclaration(&M, Intrinsic::umul_with_overflow,
                                           {B.getInt64Ty()}),
                   {F->getArg(0), F->getArg(1)});
  auto total = B.CreateExtractValue(product, 0, "bytes");
  B.CreateCondBr(B.CreateExtractValue(product, 1), failed, take);

  B.SetInsertPoint(take);
  auto p = B.CreateCall(Alloc, {total});
  B.CreateCondBr(B.CreateIsNull(p), failed, zero);

  B.SetInsertPoint(zero);
  B.CreateMemSet(p, B.getInt8(0), total, MaybeAlign(1));
  B.CreateRet(p);

  B.SetInsertPoint(failed);
  B.CreateRet(ConstantPointerNull::get(getInt8PtrTy(C)));
}

// Frees every block of a thread's pool when the thread exits. Later frees on
// the thread, by other thread-exit functions, go to free.
void defineRelease(Module &M, Function *F, GlobalVariable *State,
                   FunctionCallee FreeF) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto entry = BasicBlock::Create(C, "entry", F);
  auto list = BasicBlock::Create(C, "list", F);
  auto walk = BasicBlock::Create(C, "walk", F);
  auto block = BasicBlock::Create(C, "block", F);
  auto next = BasicBlock::Create(C, "next", F);
  auto done = BasicBlock::Create(C, "done", F);
  IRBuilder<> B(entry);
  auto S = F->getArg(0);
  B.CreateBr(list);

  B.SetInsertPoint(list);
  auto k = B.CreatePHI(B.getInt64Ty(), 2, "class");
  k->addIncoming(B.getInt64(0), entry);
  auto head = B.CreateLoad(ptrTy, listAddress(B, S, k));
  B.CreateBr(walk);

  B.SetInsertPoint(walk);
  auto cur = B.CreatePHI(ptrTy, 2);
  cur->addIncoming(head, list);
  B.CreateCondBr(B.CreateIsNull(cur), next, block);

  B.SetInsertPoint(block);
  auto link = B.CreateLoad(ptrTy, linkAddress(B, cur));
  B.CreateCall(FreeF, {cur});
  cur->addIncoming(link, block);
  B.CreateBr(walk);

  B.SetInsertPoint(next);
  auto k1 = B.CreateAdd(k, B.getInt64(1));
  k->addIncoming(k1, next);
  B.CreateCondBr(B.CreateICmpEQ(k1, B.getInt64(PoolClasses)), done, list);

  B.SetInsertPoint(done);
  B.CreateStore(noPool(C), State);
  B.CreateCall(FreeF, {S});
  B.CreateRetVoid();
}

// Creates the calling thread's pool at its first free and registers its
// release at thread exit; without that registration the thread keeps no
// blocks, so that none are lost when it exits.
void defineInit(Module &M, Function *F, GlobalVariable *State,
                FunctionCallee Calloc, FunctionCallee FreeF,
                Function *Release) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto i32 = Type::getInt32Ty(C);
  auto atexitTy = FunctionType::get(i32, {ptrTy, ptrTy, ptrTy}, false);
  auto atexit = M.getFunction("__cxa_thread_atexit_impl");
  if (!atexit)
    atexit = Function::Create(atexitTy, GlobalValue::ExternalWeakLinkage,
                              "__cxa_thread_atexit_impl", M);
  auto entry = BasicBlock::Create(C, "entry", F);
  auto allocBB = BasicBlock::Create(C, "alloc", F);
  auto registerBB = BasicBlock::Create(C, "register", F);
  auto undo = BasicBlock::Create(C, "undo", F);
  auto set = BasicBlock::Create(C, "set", F);
  auto none = BasicBlock::Create(C, "none", F);
  IRBuilder<> B(entry);
  auto atexitPtr = B.CreatePointerCast(atexit, ptrTy);
  B.CreateCondBr(B.CreateIsNull(atexitPtr), none, allocBB);

  B.SetInsertPoint(allocBB);
  auto S = B.CreateCall(Calloc, {B.getInt64(1), B.getInt64(PoolStateBytes)});
  B.CreateCondBr(B.CreateIsNull(S), none, registerBB);

  B.SetInsertPoint(registerBB);
  // The release function's address names this module's shared object, which
  // the C library then keeps loaded until the thread has exited.
  auto releasePtr = B.CreatePointerCast(Release, ptrTy);
  auto registered =
      B.CreateCall(atexitTy, B.CreatePointerCast(atexit, getUnqual(atexitTy)),
                   {releasePtr, S, releasePtr});
  B.CreateCondBr(B.CreateICmpEQ(registered, B.getInt32(0)), set, undo);

  B.SetInsertPoint(undo);
  B.CreateCall(FreeF, {S});
  B.CreateBr(none);

  B.SetInsertPoint(set);
  B.CreateStore(S, State);
  B.CreateRet(S);

  B.SetInsertPoint(none);
  B.CreateStore(noPool(C), State);
  B.CreateRet(noPool(C));
}

std::optional<PoolRuntime> getPoolRuntime(Module &M) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto i64 = Type::getInt64Ty(C);
  auto voidTy = Type::getVoidTy(C);

  bool defineAlloc_, defineCalloc_, defineRealloc_, defineFree_, defineInit_,
      defineRelease_;
  auto Alloc = poolFunction(
      M, PoolAlloc, FunctionType::get(ptrTy, {i64}, false), defineAlloc_);
  auto Calloc =
      poolFunction(M, PoolCalloc, FunctionType::get(ptrTy, {i64, i64}, false),
                   defineCalloc_);
  auto Realloc = poolFunction(M, PoolRealloc,
                              FunctionType::get(ptrTy, {ptrTy, i64}, false),
                              defineRealloc_);
  auto Free = poolFunction(
      M, PoolFree, FunctionType::get(voidTy, {ptrTy}, false), defineFree_);
  auto Init = poolFunction(M, PoolInit, FunctionType::get(ptrTy, {}, false),
                           defineInit_);
  auto Release =
      poolFunction(M, PoolRelease, FunctionType::get(voidTy, {ptrTy}, false),
                   defineRelease_);
  if (!Alloc || !Calloc || !Realloc || !Free || !Init || !Release)
    return std::nullopt;

  auto State = M.getNamedGlobal(PoolState);
  if (State && (State->getValueType() != ptrTy || !State->isThreadLocal()))
    return std::nullopt;
  if (!State) {
    State = new GlobalVariable(M, ptrTy, /*isConstant*/ false,
                               GlobalValue::LinkOnceODRLinkage,
                               ConstantPointerNull::get(ptrTy), PoolState,
                               nullptr, GlobalValue::GeneralDynamicTLSModel);
    // Default visibility, so not dso_local: a module that a frontend compiled
    // for an executable ("PIE Level") but that is linked into a shared object
    // would give a dso_local thread-local the local-exec model, which a shared
    // object cannot use. Not dso_local, it takes initial-exec there and
    // general-dynamic in a shared object's module. The derivatives of every
    // module in a process then share this one state per thread, which the
    // pool allows: each block it holds is a malloc block of a size class.
    State->setComdat(M.getOrInsertComdat(PoolState));
    State->setAlignment(Align(8));
  }

  auto Malloc = M.getOrInsertFunction("malloc", ptrTy, i64);
  auto CallocF = M.getOrInsertFunction("calloc", ptrTy, i64, i64);
  auto FreeF = M.getOrInsertFunction("free", voidTy, ptrTy);
  auto Usable = M.getOrInsertFunction("malloc_usable_size", i64, ptrTy);

  if (defineAlloc_) {
    addAllocationAttributes(Alloc, /*Fresh*/ true,
                            /*TakesPointer*/ false);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Alloc, AllocFnKind::Alloc | AllocFnKind::Uninitialized);
#endif
    defineAlloc(M, Alloc, State, Malloc);
  }
  if (defineCalloc_) {
    addAllocationAttributes(Calloc, /*Fresh*/ true,
                            /*TakesPointer*/ false);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Calloc, AllocFnKind::Alloc | AllocFnKind::Zeroed);
#endif
    defineCalloc(M, Calloc, Alloc);
  }
  if (defineInit_) {
    Init->addFnAttr(Attribute::Cold);
    defineInit(M, Init, State, CallocF, FreeF, Release);
  }
  if (defineRelease_) {
    Release->addFnAttr(Attribute::Cold);
    defineRelease(M, Release, State, FreeF);
  }
  if (defineFree_) {
    addAllocationAttributes(Free, /*Fresh*/ false,
                            /*TakesPointer*/ true);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Free, AllocFnKind::Free);
#endif
    defineFree(M, Free, State, FreeF, Usable, Init);
  }
  if (defineRealloc_) {
    addAllocationAttributes(Realloc, /*Fresh*/ true,
                            /*TakesPointer*/ true);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Realloc, AllocFnKind::Realloc);
#endif
    defineRealloc(M, Realloc, Alloc, Free, Usable);
  }
  return PoolRuntime{Alloc, Calloc, Realloc, Free};
}

// The pool function standing for a marked call, or null for a call that is
// not one of the four allocation functions.
Function *replacement(const PoolRuntime &R, CallInst *CI) {
  auto F = CI->getCalledFunction();
  if (!F)
    return nullptr;
  auto name = F->getName();
  Function *repl = nullptr;
  if (name == "malloc")
    repl = R.Alloc;
  else if (name == "calloc")
    repl = R.Calloc;
  else if (name == "realloc")
    repl = R.Realloc;
  else if (name == "free")
    repl = R.Free;
  if (!repl || repl->arg_size() != CI->arg_size())
    return nullptr;
  return repl;
}
} // namespace

bool canUsePoolAllocations(const Module &M) {
  if (!EnzymePoolAllocations || poolMaxBlock() == 0)
    return false;
  Triple T(M.getTargetTriple());
  auto arch = T.getArch();
  // The runtime asks the C library for a block's usable size and registers a
  // thread-exit function: what glibc, musl and bionic provide on Linux. A
  // derivative that a later derivative differentiates again keeps malloc and
  // free, which that one knows, as it keeps them in place of the tape arena.
  return T.isOSLinux() && (arch == Triple::x86_64 || arch == Triple::aarch64) &&
         M.getDataLayout().getPointerSizeInBits() == 64 &&
         !M.getModuleFlag("enzyme_no_tape_arena");
}

void markPoolAllocation(CallInst *CI) {
  if (!EnzymePoolAllocations || !CI)
    return;
  auto M = CI->getModule();
  if (!M || !canUsePoolAllocations(*M))
    return;
  CI->setMetadata(PoolMark, MDNode::get(CI->getContext(), {}));
}

bool hasPoolMark(const Instruction *I) { return I && I->getMetadata(PoolMark); }

bool lowerPoolAllocations(Module &M) {
  if (!EnzymePoolAllocations)
    return false;
  SmallVector<CallInst *, 16> marked;
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto CI = dyn_cast<CallInst>(&I))
          if (CI->getMetadata(PoolMark))
            marked.push_back(CI);
  if (marked.empty())
    return false;

  std::optional<PoolRuntime> R;
  if (canUsePoolAllocations(M))
    R = getPoolRuntime(M);
  if (!R) {
    for (auto CI : marked)
      CI->setMetadata(PoolMark, nullptr);
    return true;
  }

  for (auto CI : marked) {
    CI->setMetadata(PoolMark, nullptr);
    auto repl = replacement(*R, CI);
    if (!repl)
      continue;
    IRBuilder<> B(CI);
    SmallVector<Value *, 2> args;
    for (unsigned i = 0; i < CI->arg_size(); i++) {
      auto arg = CI->getArgOperand(i);
      auto ty = repl->getFunctionType()->getParamType(i);
      args.push_back(ty->isIntegerTy() ? B.CreateZExtOrTrunc(arg, ty)
                                       : B.CreatePointerCast(arg, ty));
    }
    auto NC = B.CreateCall(repl, args);
    NC->setAttributes(CI->getAttributes());
    NC->setTailCallKind(CI->getTailCallKind());
    NC->setDebugLoc(CI->getDebugLoc());
    if (!CI->getType()->isVoidTy()) {
      NC->takeName(CI);
      CI->replaceAllUsesWith(B.CreatePointerCast(NC, CI->getType()));
    }
    CI->eraseFromParent();
  }
  return true;
}
