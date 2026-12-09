; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; The copy of row 1 of rows of n records { double, i64 } starts 16 * n bytes
; in, a whole number of 16-byte records, but the records' bytes do not all
; hold one type: which field the copy starts at is not known from the offset
; alone, so the copy stays untyped (memcpy-strided-offset.ll is the case of
; records of doubles).

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)

define double @rows(i64 %n, ptr noalias %cc, ptr noalias %ch) {
entry:
  %bytes = shl i64 %n, 4
  %src = getelementptr i8, ptr %cc, i64 %bytes
  %dst = getelementptr i8, ptr %ch, i64 %bytes
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %bytes, i1 false)
  %total = shl i64 %n, 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %loop ]
  %hr = getelementptr inbounds { double, i64 }, ptr %ch, i64 %i, i32 0
  %hk = getelementptr inbounds { double, i64 }, ptr %ch, i64 %i, i32 1
  %r = load double, ptr %hr, align 8
  %k = load i64, ptr %hk, align 8
  %kd = sitofp i64 %k to double
  %rk = fmul double %r, %kd
  %acc.next = fadd double %acc, %rk
  %ck = getelementptr inbounds { double, i64 }, ptr %cc, i64 %i, i32 1
  store i64 %k, ptr %ck, align 8
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %total
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define void @dsquare(ptr %cc, ptr %dcc, ptr %ch, ptr %dch, i64 %n) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @rows, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr %cc, ptr %dcc, metadata !"enzyme_dup", ptr %ch, ptr %dch)
  ret void
}

; CHECK: Cannot deduce type of copy
