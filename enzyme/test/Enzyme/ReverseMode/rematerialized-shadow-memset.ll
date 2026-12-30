; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A buffer that lives for one round of a loop is made again in the reverse pass.
; The memset of its shadow is needed for each of the two directions. One call
; got both shadow pointers as its first argument, which is no valid IR.

; CHECK: 12 12

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@rounds = internal global i64 3
@text = private constant [7 x i8] c"%g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)
declare noalias ptr @malloc(i64)
declare void @free(ptr nocapture)
declare void @__enzyme_autodiff(...)

define internal double @f(ptr noalias %x) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %buffer = call noalias ptr @malloc(i64 32)
  call void @llvm.memset.p0.i64(ptr align 8 %buffer, i8 0, i64 32, i1 false), !enzyme_truetype !0
  %a = load double, ptr %x, align 8
  %last = getelementptr inbounds double, ptr %buffer, i64 3
  store double %a, ptr %last, align 8
  %v = load double, ptr %last, align 8
  %first = load double, ptr %buffer, align 8
  %vv = fmul double %v, %v
  %s = fadd double %vv, %first
  %r.next = fadd double %r, %s
  call void @free(ptr %buffer)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define i32 @main() {
  %x = alloca double, align 8
  %d0 = alloca double, align 8
  %d1 = alloca double, align 8
  store double 2.0, ptr %x, align 8
  store double 0.0, ptr %d0, align 8
  store double 0.0, ptr %d1, align 8
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %d0, ptr %d1)
  %a = load double, ptr %d0, align 8
  %b = load double, ptr %d1, align 8
  call i32 (ptr, ...) @printf(ptr @text, double %a, double %b)
  ret i32 0
}

!0 = !{!"Float@double", i64 0}
