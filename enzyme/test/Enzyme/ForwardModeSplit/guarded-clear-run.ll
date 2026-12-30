; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi
;
; A negative trip count skips the stores. Its product with 8 wraps to 8.
; The second pass must keep the pointer that the first pass put in the
; shadow. When the loop runs and stores numbers instead, clear their
; derivatives even with runtime activity, in both directions.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1 immarg)
declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_fwdsplit(ptr, ...)

define internal void @put(ptr noalias %a, ptr %x) noinline {
  store ptr %x, ptr %a
  ret void
}

define internal void @skipped(ptr noalias %x, ptr noalias %a, i64 %n, i64 %i, ptr noalias %out) noinline {
entry:
  %bytes = shl i64 %n, 3
  %runs = icmp sgt i64 %n, 0
  br i1 %runs, label %init, label %clear
init:
  %v = load double, ptr %x
  br label %loop
loop:
  %k = phi i64 [ 0, %init ], [ %next, %loop ]
  %p = getelementptr double, ptr %a, i64 %k
  store double %v, ptr %p
  %next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %clear, label %loop
clear:
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 %bytes, i1 false)
  %slot = getelementptr double, ptr %a, i64 %i
  call void @put(ptr %slot, ptr %x)
  %z = load double, ptr %x
  %twice = fmul double %z, 2.0
  store double %twice, ptr %out
  ret void
}

define internal void @filled(ptr noalias %x, ptr noalias %a, i64 %n, ptr noalias %out) noinline {
entry:
  %bytes = shl i64 %n, 3
  %runs = icmp sgt i64 %n, 0
  br i1 %runs, label %init, label %clear
init:
  %v = load double, ptr %x
  br label %loop
loop:
  %k = phi i64 [ 0, %init ], [ %next, %loop ]
  %p = getelementptr double, ptr %a, i64 %k
  store double %v, ptr %p
  %next = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %clear, label %loop
clear:
  %before = load double, ptr %a
  call void @llvm.memset.p0.i64(ptr %a, i8 0, i64 %bytes, i1 false)
  %after = load double, ptr %a
  %sum = fadd double %before, %after
  store double %sum, ptr %out
  ret void
}

define i32 @main() {
  %x = alloca double
  %dx = alloca double
  %ex = alloca double
  %a = alloca double
  %da = alloca double
  %ea = alloca double
  %o = alloca double
  %d = alloca double
  %e = alloca double
  store double 3.0, ptr %x
  store double 1.0, ptr %dx
  store double 5.0, ptr %ex
  store double 0.0, ptr %da
  store double 0.0, ptr %ea
  %t = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @skipped, ptr %x, ptr %dx, ptr %a, ptr %da, i64 -2305843009213693951, i64 0, ptr %o, ptr %d)
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @skipped, ptr %x, ptr %dx, ptr %a, ptr %da, i64 -2305843009213693951, i64 0, ptr %o, ptr %d, ptr %t)
  %p = load ptr, ptr %da
  %lost = icmp ne ptr %p, %dx
  store double 0.0, ptr %da
  %u = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @filled, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, ptr %x, ptr %dx, ptr %ex, ptr %a, ptr %da, ptr %ea, i64 1, ptr %o, ptr %d, ptr %e)
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @filled, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, ptr %x, ptr %dx, ptr %ex, ptr %a, ptr %da, ptr %ea, i64 1, ptr %o, ptr %d, ptr %e, ptr %u)
  %one = load double, ptr %d
  %two = load double, ptr %e
  %bad1 = fcmp une double %one, 1.0
  %bad2 = fcmp une double %two, 5.0
  %a1 = select i1 %lost, i32 1, i32 0
  %a2 = select i1 %bad1, i32 2, i32 0
  %a3 = select i1 %bad2, i32 4, i32 0
  %r = or i32 %a1, %a2
  %result = or i32 %r, %a3
  ret i32 %result
}
