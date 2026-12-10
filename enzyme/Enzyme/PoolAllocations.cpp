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
// The caller's pool (-enzyme-pool-allocations=caller) keeps the same lists in
// state the program creates with __enzyme_pool_create, and the pool a
// derivative call was given is found through one thread-local pointer, set
// for the length of the call. It asks the C library nothing but malloc and
// free: every block starts with a 16-byte header, which names the block's
// class (or, for a block too large for a class, its size) and links it into
// a free list while the pool keeps it, and the derivative gets the address
// after the header. A block a pool function finds no header on (none of
// Enzyme's own frees passes one) goes to free or realloc as it is.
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

namespace {
enum class PoolMode {
  Off,
  // A per-thread pool the module keeps, on Linux.
  Linux,
  // A pool the program creates and gives to each derivative call.
  Caller,
};
} // namespace

// Off by default, as the tape arena is, so that the tests of the allocations
// it replaces keep them; a frontend that compiles derivatives to be run many
// times turns it on.
static llvm::cl::opt<PoolMode> EnzymePoolAllocations(
    "enzyme-pool-allocations", cl::init(PoolMode::Off), cl::Hidden,
    cl::ValueOptional,
    cl::desc("Take the memory a derivative owns (caches, shadows, growing "
             "buffers, tape arena chunks) from a pool, which keeps freed "
             "blocks for the next gradient, instead of one malloc and free "
             "each: a per-thread pool emitted into the module (Linux), or "
             "with =caller the pool the program gives each derivative call "
             "(32- and 64-bit targets)"),
    cl::values(
        clEnumValN(PoolMode::Caller, "caller",
                   "The pool a program creates with __enzyme_pool_create and "
                   "gives a derivative call with enzyme_pool"),
        clEnumValN(PoolMode::Linux, "true", "A per-thread pool (Linux)"),
        clEnumValN(PoolMode::Linux, "1", "A per-thread pool (Linux)"),
        clEnumValN(PoolMode::Off, "false", "No pool"),
        clEnumValN(PoolMode::Off, "0", "No pool"),
        // The option alone.
        clEnumValN(PoolMode::Linux, "", "")));

// For tests: a block without the caller's pool header that reaches a pool
// function stops the program instead of going to free or realloc as it is,
// so that a run shows no such block ever reached the pool.
static llvm::cl::opt<bool> EnzymePoolTrapForeign(
    "enzyme-pool-trap-foreign", cl::init(false), cl::Hidden,
    cl::desc("Trap where a block without the header of the pool of "
             "-enzyme-pool-allocations=caller reaches the pool"));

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

// The caller's pool. Its state has one pointer per list, then a size_t count.
constexpr const char *CallerCurrent = "__enzyme_pool2_current";
constexpr const char *CallerAlloc = "__enzyme_pool2_alloc";
constexpr const char *CallerCalloc = "__enzyme_pool2_calloc";
constexpr const char *CallerRealloc = "__enzyme_pool2_realloc";
constexpr const char *CallerFree = "__enzyme_pool2_free";
constexpr const char *CallerSwap = "__enzyme_pool2_swap";
constexpr const char *CallerFamily = "__enzyme_pool2";
constexpr const char *PoolCreate = "__enzyme_pool_create";
constexpr const char *PoolDestroy = "__enzyme_pool_destroy";
// A block's header: a size_t tag, then its pointer link while a free list
// holds it or its size_t size for a larger block. Pad to 16 bytes to preserve
// malloc alignment on both 32- and 64-bit targets.
constexpr uint64_t HeaderBytes = 16;
// The tag is this word with the class in its low bits ("EnzymePo").
constexpr uint64_t HeaderTag = 0x456e7a796d65506fULL;
// The smallest class: the header alone.
constexpr uint64_t CallerMinClass = 4;

uint64_t poolLimit() { return EnzymePoolThreadBytes; }

// The largest class a request is rounded up to, the largest power of two
// within the limit: a larger request is a block of its own size.
uint64_t poolMaxBlock(uint64_t limit = poolLimit()) {
  if (limit < PoolMinBlock)
    return 0;
  uint64_t block = PoolMinBlock;
  while (block <= limit / 2)
    block <<= 1;
  return block;
}

// The class of poolMaxBlock: the largest list a request takes a block from.
uint64_t poolMaxClass(uint64_t block = poolMaxBlock()) {
  uint64_t k = 0;
  for (; block > 1; block >>= 1)
    k++;
  return k;
}

// The caller runtime uses the target's size_t for allocation sizes, tags and
// byte counts. The Linux runtime is still restricted to 64-bit targets.
IntegerType *poolSizeType(Module &M) {
  return M.getDataLayout().getIntPtrType(M.getContext());
}

IntegerType *poolSizeType(IRBuilder<> &B) {
  return poolSizeType(*B.GetInsertBlock()->getModule());
}

ConstantInt *poolSize(IRBuilder<> &B, uint64_t Value) {
  return ConstantInt::get(poolSizeType(B), Value);
}

uint64_t callerPoolLimit(Module &M) {
  return std::min(
      poolLimit(),
      APInt::getMaxValue(poolSizeType(M)->getBitWidth()).getZExtValue());
}

uint64_t poolBytesOffset(Module &M) {
  return PoolClasses * M.getDataLayout().getPointerSize();
}

uint64_t poolStateBytes(Module &M) {
  return poolBytesOffset(M) + M.getDataLayout().getPointerSize();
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
void addAllocationAttributes(Function *F, bool Fresh, bool TakesPointer,
                             StringRef Family = PoolFamily) {
  F->addFnAttr(Attribute::WillReturn);
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesInaccessibleMemOrArgMem();
#else
  F->addFnAttr(Attribute::InaccessibleMemOrArgMemOnly);
#endif
  F->addFnAttr("alloc-family", Family);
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
      B.CreateInBoundsGEP(
          B.getInt8Ty(), S,
          poolSize(B, poolBytesOffset(*B.GetInsertBlock()->getModule()))),
      getUnqual(poolSizeType(B)));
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
      getIntrinsicDeclaration(&M, Intrinsic::ctlz, {V->getType()}),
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
                                           {F->getArg(0)->getType()}),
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

// The caller's pool.

// The pointer to the pool the running derivative call was given, per thread.
// Only the pool's functions and the code around a derivative call, which sets
// it for the length of the call, touch it. The modules of a program share it:
// that is safe, as each call restores the pointer it replaced, and the blocks
// of every module carry the same header. It is not dso_local, so it links
// into a shared object from a module compiled for an executable.
//  - A common symbol on ELF and Mach-O, where it is a weak definition, and a
//    C backend prints it as a declaration and one weak definition.
//  - On COFF, where a weak definition of each module would collide, and on
//    WebAssembly, which does not support common symbols, a linkonce_odr one
//    in a comdat of its own name.
GlobalVariable *getCallerCurrent(Module &M) {
  auto ptrTy = getInt8PtrTy(M.getContext());
  if (auto G = M.getNamedGlobal(CallerCurrent)) {
    if (G->getValueType() != ptrTy || !G->isThreadLocal())
      return nullptr;
    return G;
  }
  Triple T(M.getTargetTriple());
  bool comdat = T.isOSBinFormatCOFF() || T.isOSBinFormatWasm();
  auto G = new GlobalVariable(M, ptrTy, /*isConstant*/ false,
                              comdat ? GlobalValue::LinkOnceODRLinkage
                                     : GlobalValue::CommonLinkage,
                              ConstantPointerNull::get(ptrTy), CallerCurrent,
                              nullptr, GlobalValue::GeneralDynamicTLSModel);
  if (comdat)
    G->setComdat(M.getOrInsertComdat(CallerCurrent));
  G->setAlignment(M.getDataLayout().getABITypeAlign(ptrTy));
  return G;
}

// A function of the caller's pool's runtime, private to the module: an
// existing definition is kept, a missing one is defined by the caller.
// Returns null when the module has a different function of that name.
Function *callerPoolFunction(Module &M, StringRef Name, FunctionType *FT,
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
    F->setLinkage(GlobalValue::InternalLinkage);
    F->addFnAttr(Attribute::NoUnwind);
    F->addFnAttr(Attribute::NoInline);
  }
  return F;
}

// The header of a block: the tag in its first word, and its link or its size
// in its second.
Value *headerTagAddress(IRBuilder<> &B, Value *Raw) {
  return B.CreatePointerCast(Raw, getUnqual(poolSizeType(B)));
}

Value *headerLinkAddress(IRBuilder<> &B, Value *Raw) {
  return B.CreatePointerCast(
      B.CreateInBoundsGEP(B.getInt8Ty(), Raw,
                          poolSize(B, poolSizeType(B)->getBitWidth() / 8)),
      getUnqual(getInt8PtrTy(B.getContext())));
}

Value *headerSizeAddress(IRBuilder<> &B, Value *Raw) {
  return B.CreatePointerCast(
      B.CreateInBoundsGEP(B.getInt8Ty(), Raw,
                          poolSize(B, poolSizeType(B)->getBitWidth() / 8)),
      getUnqual(poolSizeType(B)));
}

// The address the derivative gets for a block, and back.
Value *userAddress(IRBuilder<> &B, Value *Raw) {
  return B.CreateInBoundsGEP(B.getInt8Ty(), Raw, poolSize(B, HeaderBytes));
}

Value *rawAddress(IRBuilder<> &B, Value *P) {
  return B.CreateGEP(B.getInt8Ty(), P, poolSize(B, -(int64_t)HeaderBytes),
                     "raw");
}

// Classes run from CallerMinClass up to one less than the size_t width.
// The width itself marks a larger block; anything else has no pool header.
Value *headerClass(IRBuilder<> &B, Value *Raw) {
  return B.CreateXor(B.CreateLoad(poolSizeType(B), headerTagAddress(B, Raw)),
                     poolSize(B, HeaderTag), "class");
}

Value *isForeign(IRBuilder<> &B, Value *K) {
  return B.CreateICmpUGT(
      B.CreateSub(K, poolSize(B, CallerMinClass)),
      poolSize(B, poolSizeType(B)->getBitWidth() - CallerMinClass));
}

void emitForeign(IRBuilder<> &B) {
  auto &M = *B.GetInsertBlock()->getModule();
  B.CreateCall(getIntrinsicDeclaration(&M, Intrinsic::trap));
  B.CreateUnreachable();
}

void defineCallerAlloc(Module &M, Function *F, GlobalVariable *Current,
                       FunctionCallee Malloc) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto entry = BasicBlock::Create(C, "entry", F);
  auto sized = BasicBlock::Create(C, "class", F);
  auto look = BasicBlock::Create(C, "look", F);
  auto pop = BasicBlock::Create(C, "pop", F);
  auto fresh = BasicBlock::Create(C, "fresh", F);
  auto tag = BasicBlock::Create(C, "tag", F);
  auto large = BasicBlock::Create(C, "large", F);
  auto largeAlloc = BasicBlock::Create(C, "large.alloc", F);
  auto largeTag = BasicBlock::Create(C, "large.tag", F);
  auto failed = BasicBlock::Create(C, "failed", F);
  IRBuilder<> B(entry);
  auto n = F->getArg(0);
  B.CreateCondBr(
      B.CreateICmpUGT(
          n, poolSize(B, poolMaxBlock(callerPoolLimit(M)) - HeaderBytes)),
      large, sized);

  // The smallest power of two that holds the header and the request.
  B.SetInsertPoint(sized);
  auto total = B.CreateAdd(n, poolSize(B, HeaderBytes), "total");
  auto k = B.CreateSub(poolSize(B, poolSizeType(B)->getBitWidth()),
                       ctlz(B, B.CreateSub(total, poolSize(B, 1))), "class");
  auto size = B.CreateShl(poolSize(B, 1), k, "size");
  auto S = B.CreateLoad(ptrTy, Current, "pool");
  B.CreateCondBr(B.CreateIsNull(S), fresh, look);

  B.SetInsertPoint(look);
  auto list = listAddress(B, S, k);
  auto head = B.CreateLoad(ptrTy, list, "head");
  B.CreateCondBr(B.CreateIsNull(head), fresh, pop);

  B.SetInsertPoint(pop);
  B.CreateStore(B.CreateLoad(ptrTy, headerLinkAddress(B, head)), list);
  auto bytes = bytesAddress(B, S);
  B.CreateStore(B.CreateSub(B.CreateLoad(poolSizeType(B), bytes), size), bytes);
  B.CreateRet(userAddress(B, head));

  B.SetInsertPoint(fresh);
  auto raw = B.CreateCall(Malloc, {size}, "raw");
  B.CreateCondBr(B.CreateIsNull(raw), failed, tag);

  B.SetInsertPoint(tag);
  B.CreateStore(B.CreateXor(k, poolSize(B, HeaderTag)),
                headerTagAddress(B, raw));
  B.CreateRet(userAddress(B, raw));

  // A block above the largest class, which no pool keeps, records its size.
  B.SetInsertPoint(large);
  B.CreateCondBr(B.CreateICmpUGT(n, poolSize(B, ~HeaderBytes)), failed,
                 largeAlloc);

  B.SetInsertPoint(largeAlloc);
  auto largeTotal = B.CreateAdd(n, poolSize(B, HeaderBytes), "total");
  auto largeRaw = B.CreateCall(Malloc, {largeTotal}, "raw");
  B.CreateCondBr(B.CreateIsNull(largeRaw), failed, largeTag);

  B.SetInsertPoint(largeTag);
  B.CreateStore(poolSize(B, poolSizeType(B)->getBitWidth() ^ HeaderTag),
                headerTagAddress(B, largeRaw));
  B.CreateStore(largeTotal, headerSizeAddress(B, largeRaw));
  B.CreateRet(userAddress(B, largeRaw));

  B.SetInsertPoint(failed);
  B.CreateRet(ConstantPointerNull::get(ptrTy));
}

void defineCallerFree(Module &M, Function *F, GlobalVariable *Current,
                      FunctionCallee FreeF) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto entry = BasicBlock::Create(C, "entry", F);
  auto header = BasicBlock::Create(C, "header", F);
  auto known = BasicBlock::Create(C, "known", F);
  auto state = BasicBlock::Create(C, "state", F);
  auto room = BasicBlock::Create(C, "room", F);
  auto push = BasicBlock::Create(C, "push", F);
  auto release = BasicBlock::Create(C, "release", F);
  auto foreign = BasicBlock::Create(C, "foreign", F);
  auto done = BasicBlock::Create(C, "done", F);
  IRBuilder<> B(entry);
  auto p = F->getArg(0);
  B.CreateCondBr(B.CreateIsNull(p), done, header);

  B.SetInsertPoint(header);
  auto raw = rawAddress(B, p);
  auto k = headerClass(B, raw);
  B.CreateCondBr(isForeign(B, k), foreign, known);

  // A larger block, or one of a class this module's pool does not keep.
  B.SetInsertPoint(known);
  B.CreateCondBr(B.CreateICmpUGT(k, poolSize(B, poolMaxClass(poolMaxBlock(
                                                    callerPoolLimit(M))))),
                 release, state);

  B.SetInsertPoint(state);
  auto S = B.CreateLoad(ptrTy, Current, "pool");
  B.CreateCondBr(B.CreateIsNull(S), release, room);

  B.SetInsertPoint(room);
  auto bytes = bytesAddress(B, S);
  auto previous = B.CreateLoad(poolSizeType(B), bytes);
  auto kept = B.CreateAdd(previous, B.CreateShl(poolSize(B, 1), k));
  B.CreateCondBr(
      B.CreateOr(B.CreateICmpUGT(kept, poolSize(B, callerPoolLimit(M))),
                 B.CreateICmpULT(kept, previous)),
      release, push);

  B.SetInsertPoint(push);
  auto list = listAddress(B, S, k);
  B.CreateStore(B.CreateLoad(ptrTy, list), headerLinkAddress(B, raw));
  B.CreateStore(raw, list);
  B.CreateStore(kept, bytes);
  B.CreateRetVoid();

  B.SetInsertPoint(release);
  B.CreateCall(FreeF, {raw});
  B.CreateRetVoid();

  B.SetInsertPoint(foreign);
  if (EnzymePoolTrapForeign)
    emitForeign(B);
  else {
    B.CreateCall(FreeF, {p});
    B.CreateRetVoid();
  }

  B.SetInsertPoint(done);
  B.CreateRetVoid();
}

void defineCallerRealloc(Module &M, Function *F, Function *Alloc,
                         Function *FreeP, FunctionCallee ReallocF) {
  auto &C = M.getContext();
  auto entry = BasicBlock::Create(C, "entry", F);
  auto fresh = BasicBlock::Create(C, "fresh", F);
  auto header = BasicBlock::Create(C, "header", F);
  auto known = BasicBlock::Create(C, "known", F);
  auto classCap = BasicBlock::Create(C, "class.capacity", F);
  auto largeCap = BasicBlock::Create(C, "large.capacity", F);
  auto decide = BasicBlock::Create(C, "decide", F);
  auto same = BasicBlock::Create(C, "same", F);
  auto move = BasicBlock::Create(C, "move", F);
  auto copy = BasicBlock::Create(C, "copy", F);
  auto failed = BasicBlock::Create(C, "failed", F);
  auto foreign = BasicBlock::Create(C, "foreign", F);
  IRBuilder<> B(entry);
  auto p = F->getArg(0);
  auto n = F->getArg(1);
  B.CreateCondBr(B.CreateIsNull(p), fresh, header);

  B.SetInsertPoint(fresh);
  B.CreateRet(B.CreateCall(Alloc, {n}));

  B.SetInsertPoint(header);
  auto raw = rawAddress(B, p);
  auto k = headerClass(B, raw);
  B.CreateCondBr(isForeign(B, k), foreign, known);

  B.SetInsertPoint(known);
  B.CreateCondBr(B.CreateICmpEQ(k, poolSize(B, poolSizeType(B)->getBitWidth())),
                 largeCap, classCap);

  // What the block holds after its header.
  B.SetInsertPoint(classCap);
  auto ofClass =
      B.CreateSub(B.CreateShl(poolSize(B, 1), k), poolSize(B, HeaderBytes));
  B.CreateBr(decide);

  B.SetInsertPoint(largeCap);
  auto ofLarge =
      B.CreateSub(B.CreateLoad(poolSizeType(B), headerSizeAddress(B, raw)),
                  poolSize(B, HeaderBytes));
  B.CreateBr(decide);

  // A block that already holds the request stays, as realloc may keep it.
  B.SetInsertPoint(decide);
  auto capacity = B.CreatePHI(poolSizeType(B), 2, "capacity");
  capacity->addIncoming(ofClass, classCap);
  capacity->addIncoming(ofLarge, largeCap);
  B.CreateCondBr(B.CreateICmpULE(n, capacity), same, move);

  B.SetInsertPoint(same);
  B.CreateRet(p);

  // Like realloc, a failed move leaves the block as it was.
  B.SetInsertPoint(move);
  auto q = B.CreateCall(Alloc, {n});
  B.CreateCondBr(B.CreateIsNull(q), failed, copy);

  B.SetInsertPoint(copy);
  B.CreateMemCpy(q, MaybeAlign(1), p, MaybeAlign(1), capacity);
  B.CreateCall(FreeP, {p});
  B.CreateRet(q);

  B.SetInsertPoint(failed);
  B.CreateRet(ConstantPointerNull::get(getInt8PtrTy(C)));

  B.SetInsertPoint(foreign);
  if (EnzymePoolTrapForeign)
    emitForeign(B);
  else
    B.CreateRet(B.CreateCall(ReallocF, {p, n}));
}

std::optional<PoolRuntime> getCallerPoolRuntime(Module &M) {
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto sizeTy = poolSizeType(M);
  auto voidTy = Type::getVoidTy(C);

  bool defineAlloc_, defineCalloc_, defineRealloc_, defineFree_;
  auto Alloc = callerPoolFunction(
      M, CallerAlloc, FunctionType::get(ptrTy, {sizeTy}, false), defineAlloc_);
  auto Calloc = callerPoolFunction(
      M, CallerCalloc, FunctionType::get(ptrTy, {sizeTy, sizeTy}, false),
      defineCalloc_);
  auto Realloc = callerPoolFunction(
      M, CallerRealloc, FunctionType::get(ptrTy, {ptrTy, sizeTy}, false),
      defineRealloc_);
  auto Free = callerPoolFunction(
      M, CallerFree, FunctionType::get(voidTy, {ptrTy}, false), defineFree_);
  auto Current = getCallerCurrent(M);
  if (!Alloc || !Calloc || !Realloc || !Free || !Current)
    return std::nullopt;

  auto Malloc = M.getOrInsertFunction("malloc", ptrTy, sizeTy);
  auto FreeF = M.getOrInsertFunction("free", voidTy, ptrTy);

  if (defineAlloc_) {
    addAllocationAttributes(Alloc, /*Fresh*/ true, /*TakesPointer*/ false,
                            CallerFamily);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Alloc, AllocFnKind::Alloc | AllocFnKind::Uninitialized);
#endif
    defineCallerAlloc(M, Alloc, Current, Malloc);
  }
  if (defineCalloc_) {
    addAllocationAttributes(Calloc, /*Fresh*/ true, /*TakesPointer*/ false,
                            CallerFamily);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Calloc, AllocFnKind::Alloc | AllocFnKind::Zeroed);
#endif
    defineCalloc(M, Calloc, Alloc);
  }
  if (defineFree_) {
    addAllocationAttributes(Free, /*Fresh*/ false, /*TakesPointer*/ true,
                            CallerFamily);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Free, AllocFnKind::Free);
#endif
    defineCallerFree(M, Free, Current, FreeF);
  }
  if (defineRealloc_) {
    addAllocationAttributes(Realloc, /*Fresh*/ true, /*TakesPointer*/ true,
                            CallerFamily);
#if LLVM_VERSION_MAJOR >= 15
    addAllocKind(Realloc, AllocFnKind::Realloc);
#endif
    FunctionCallee ReallocF =
        EnzymePoolTrapForeign
            ? FunctionCallee()
            : M.getOrInsertFunction("realloc", ptrTy, ptrTy, sizeTy);
    defineCallerRealloc(M, Realloc, Alloc, Free, ReallocF);
  }
  return PoolRuntime{Alloc, Calloc, Realloc, Free};
}

// A function of the program's interface to the caller's pool: defined, where
// it is only declared, weak and of default visibility, so that a program
// calls it from any file and several modules may each define it.
Function *poolInterfaceFunction(Module &M, StringRef Name, FunctionType *FT,
                                bool Wanted) {
  auto F = M.getFunction(Name);
  if (!F && !Wanted)
    return nullptr;
  if (F && (!F->empty() || F->getFunctionType() != FT))
    return nullptr;
  if (!F)
    F = cast<Function>(M.getOrInsertFunction(Name, FT).getCallee());
  F->setLinkage(GlobalValue::WeakODRLinkage);
  F->setVisibility(GlobalValue::DefaultVisibility);
  if (Triple(M.getTargetTriple()).supportsCOMDAT())
    F->setComdat(M.getOrInsertComdat(Name));
  F->addFnAttr(Attribute::NoUnwind);
  return F;
}

// __enzyme_pool_create and __enzyme_pool_destroy, where the module declares
// them or one of its derivative calls was given a pool. A pool is the state
// of the per-thread pool: one free list per class, then the bytes they hold.
bool defineCallerPoolInterface(Module &M) {
  auto pointerBits = M.getDataLayout().getPointerSizeInBits();
  if (pointerBits != 32 && pointerBits != 64)
    return false;
  auto &C = M.getContext();
  auto ptrTy = getInt8PtrTy(C);
  auto sizeTy = poolSizeType(M);
  auto voidTy = Type::getVoidTy(C);
  bool bound = M.getNamedGlobal(CallerCurrent) != nullptr;
  bool changed = false;

  if (auto Create = poolInterfaceFunction(
          M, PoolCreate, FunctionType::get(ptrTy, {}, false), bound)) {
    auto CallocF = M.getOrInsertFunction("calloc", ptrTy, sizeTy, sizeTy);
    IRBuilder<> B(BasicBlock::Create(C, "entry", Create));
    B.CreateRet(B.CreateCall(CallocF,
                             {poolSize(B, 1), poolSize(B, poolStateBytes(M))}));
    changed = true;
  }

  if (auto Destroy = poolInterfaceFunction(
          M, PoolDestroy, FunctionType::get(voidTy, {ptrTy}, false), bound)) {
    auto FreeF = M.getOrInsertFunction("free", voidTy, ptrTy);
    auto entry = BasicBlock::Create(C, "entry", Destroy);
    auto list = BasicBlock::Create(C, "list", Destroy);
    auto walk = BasicBlock::Create(C, "walk", Destroy);
    auto block = BasicBlock::Create(C, "block", Destroy);
    auto next = BasicBlock::Create(C, "next", Destroy);
    auto end = BasicBlock::Create(C, "end", Destroy);
    auto done = BasicBlock::Create(C, "done", Destroy);
    IRBuilder<> B(entry);
    auto S = Destroy->getArg(0);
    B.CreateCondBr(B.CreateIsNull(S), done, list);

    B.SetInsertPoint(list);
    auto k = B.CreatePHI(sizeTy, 2, "class");
    k->addIncoming(poolSize(B, 0), entry);
    auto head = B.CreateLoad(ptrTy, listAddress(B, S, k));
    B.CreateBr(walk);

    B.SetInsertPoint(walk);
    auto cur = B.CreatePHI(ptrTy, 2);
    cur->addIncoming(head, list);
    B.CreateCondBr(B.CreateIsNull(cur), next, block);

    B.SetInsertPoint(block);
    auto link = B.CreateLoad(ptrTy, headerLinkAddress(B, cur));
    B.CreateCall(FreeF, {cur});
    cur->addIncoming(link, block);
    B.CreateBr(walk);

    B.SetInsertPoint(next);
    auto k1 = B.CreateAdd(k, poolSize(B, 1));
    k->addIncoming(k1, next);
    B.CreateCondBr(B.CreateICmpEQ(k1, poolSize(B, PoolClasses)), end, list);

    B.SetInsertPoint(end);
    B.CreateCall(FreeF, {S});
    B.CreateRetVoid();

    B.SetInsertPoint(done);
    B.CreateRetVoid();
    changed = true;
  }
  return changed;
}

// Sets the calling thread's pool and returns the one it had: the only
// function besides the pool's own that touches the pointer. It counts, as
// they do, as touching only memory of the pool's own, so that no call of
// theirs moves across it, and no call of it is dead. It stays a call, and
// out of attribute inference, which would see a global's load and store and
// drop that.
Function *getCallerSwap(Module &M, GlobalVariable *Current) {
  auto ptrTy = getInt8PtrTy(M.getContext());
  bool define;
  auto F = callerPoolFunction(M, CallerSwap,
                              FunctionType::get(ptrTy, {ptrTy}, false), define);
  if (!F || !define)
    return F;
#if LLVM_VERSION_MAJOR >= 16
  F->setOnlyAccessesInaccessibleMemory();
#else
  F->addFnAttr(Attribute::InaccessibleMemOnly);
#endif
  F->addFnAttr(Attribute::WillReturn);
  F->addFnAttr(Attribute::OptimizeNone);
  // A derivative of the code around a derivative call leaves it alone.
  F->addFnAttr("enzyme_inactive");
  IRBuilder<> B(BasicBlock::Create(M.getContext(), "entry", F));
  auto Previous = B.CreateLoad(ptrTy, Current, "previous");
  B.CreateStore(F->getArg(0), Current);
  B.CreateRet(Previous);
  return F;
}

bool isCallerMode() { return EnzymePoolAllocations == PoolMode::Caller; }

// The pool function standing for a marked call, or null for a call that is
// not one of the four allocation functions. A call may pass a size of another
// width than the declaration's (BLAS caches are sized by the BLAS integer),
// which getCalledFunction does not see through: the pool function takes it
// widened, as an allocation whose free goes to the pool must come from it.
Function *replacement(const PoolRuntime &R, CallInst *CI) {
  auto F = dyn_cast<Function>(CI->getCalledOperand()->stripPointerCasts());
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
  if (EnzymePoolAllocations == PoolMode::Off || poolMaxBlock() == 0)
    return false;
  // A derivative that a later derivative differentiates again keeps malloc
  // and free, which that one knows, as it keeps them in place of the tape
  // arena.
  if (M.getModuleFlag("enzyme_no_tape_arena"))
    return false;
  // The caller's pool asks the C library for malloc and free alone.
  auto pointerBits = M.getDataLayout().getPointerSizeInBits();
  if (isCallerMode())
    return pointerBits == 32 || pointerBits == 64;
  if (pointerBits != 64)
    return false;
  Triple T(M.getTargetTriple());
  auto arch = T.getArch();
  // The per-thread pool asks the C library for a block's usable size and
  // registers a thread-exit function: what glibc, musl and bionic provide on
  // Linux.
  return T.isOSLinux() && (arch == Triple::x86_64 || arch == Triple::aarch64);
}

bool poolAllocationsNeedPairing(const Module &M) {
  return isCallerMode() && canUsePoolAllocations(M);
}

Value *bindCallerPool(IRBuilder<> &B, Value *Pool) {
  if (!Pool)
    return nullptr;
  auto &M = *B.GetInsertBlock()->getModule();
  if (!poolAllocationsNeedPairing(M))
    return nullptr;
  auto Current = getCallerCurrent(M);
  if (!Current)
    return nullptr;
  auto Swap = getCallerSwap(M, Current);
  if (!Swap)
    return nullptr;
  auto ptrTy = getInt8PtrTy(M.getContext());
  Value *P = Pool->getType()->isIntegerTy() ? B.CreateIntToPtr(Pool, ptrTy)
                                            : B.CreatePointerCast(Pool, ptrTy);
  return B.CreateCall(Swap, {P}, "enzyme_pool_prev");
}

void restoreCallerPool(IRBuilder<> &B, Value *Previous) {
  if (!Previous)
    return;
  B.CreateCall(cast<CallInst>(Previous)->getCalledFunction(), {Previous});
}

void markPoolAllocation(CallInst *CI) {
  if (EnzymePoolAllocations == PoolMode::Off || !CI)
    return;
  auto M = CI->getModule();
  if (!M || !canUsePoolAllocations(*M))
    return;
  CI->setMetadata(PoolMark, MDNode::get(CI->getContext(), {}));
}

bool hasPoolMark(const Instruction *I) { return I && I->getMetadata(PoolMark); }

void clearPoolMark(CallInst *CI) {
  if (CI)
    CI->setMetadata(PoolMark, nullptr);
}

bool lowerPoolAllocations(Module &M) {
  // Wherever the program asks for them, so that it builds with the option off
  // too, when its derivatives keep malloc and free.
  bool defined = defineCallerPoolInterface(M);
  if (EnzymePoolAllocations == PoolMode::Off)
    return defined;
  SmallVector<CallInst *, 16> marked;
  for (auto &F : M)
    for (auto &BB : F)
      for (auto &I : BB)
        if (auto CI = dyn_cast<CallInst>(&I))
          if (CI->getMetadata(PoolMark))
            marked.push_back(CI);
  if (marked.empty())
    return defined;

  std::optional<PoolRuntime> R;
  if (canUsePoolAllocations(M))
    R = isCallerMode() ? getCallerPoolRuntime(M) : getPoolRuntime(M);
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
