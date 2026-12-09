; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; LLVM's loop idiom pass turns a loop that copies an array of records
; { double, double } row by row into one memcpy per row, at an offset known
; only at run time: row 1 of rows of n records starts 16 * n bytes in. Type
; analysis gives that address no type, so the reverse pass stopped with
; "Cannot deduce type of copy". The offset's four known zero low bits make it
; a whole number of 16-byte records, and every byte type analysis knows of
; either array is a double, so the copy is differentiated as one of doubles.
; @rows copies both rows of cc into ch, then writes { 2 r - i, 3 i } of each
; record of ch back into cc. @model fills cc with { x^2, x } for each of the n
; inputs, twice, and sums cc after @rows: the gradient is 2 (4 x + 2).

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [41 x i8] c"dx %.1f %.1f %.1f expect %.1f %.1f %.1f\0A\00", align 1

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define void @rows(i64 %n, ptr noalias %cc, ptr noalias %ch) noinline {
entry:
  %bytes = shl i64 %n, 4
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %ch, ptr align 8 %cc, i64 %bytes, i1 false)
  %src = getelementptr i8, ptr %cc, i64 %bytes
  %dst = getelementptr i8, ptr %ch, i64 %bytes
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 %bytes, i1 false)
  %total = shl i64 %n, 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %hr = getelementptr inbounds { double, double }, ptr %ch, i64 %i, i32 0
  %hi = getelementptr inbounds { double, double }, ptr %ch, i64 %i, i32 1
  %r = load double, ptr %hr, align 8
  %im = load double, ptr %hi, align 8
  %r2 = fmul double %r, 2.000000e+00
  %nr = fsub double %r2, %im
  %ni = fmul double %im, 3.000000e+00
  %cr = getelementptr inbounds { double, double }, ptr %cc, i64 %i, i32 0
  %ci = getelementptr inbounds { double, double }, ptr %cc, i64 %i, i32 1
  store double %nr, ptr %cr, align 8
  store double %ni, ptr %ci, align 8
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i.next, %total
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define double @model(ptr %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 5
  %cc = call noalias ptr @malloc(i64 %bytes)
  %ch = call noalias ptr @malloc(i64 %bytes)
  %total = shl i64 %n, 1
  br label %fill

fill:
  %j = phi i64 [ 0, %entry ], [ %j.next, %fill ]
  %k = urem i64 %j, %n
  %xp = getelementptr inbounds double, ptr %x, i64 %k
  %xv = load double, ptr %xp, align 8
  %sq = fmul double %xv, %xv
  %fr = getelementptr inbounds { double, double }, ptr %cc, i64 %j, i32 0
  %fi = getelementptr inbounds { double, double }, ptr %cc, i64 %j, i32 1
  store double %sq, ptr %fr, align 8
  store double %xv, ptr %fi, align 8
  %j.next = add nuw i64 %j, 1
  %filled = icmp eq i64 %j.next, %total
  br i1 %filled, label %run, label %fill

run:
  call void @rows(i64 %n, ptr %cc, ptr %ch)
  br label %sum

sum:
  %m = phi i64 [ 0, %run ], [ %m.next, %sum ]
  %acc = phi double [ 0.000000e+00, %run ], [ %acc.next, %sum ]
  %sr = getelementptr inbounds { double, double }, ptr %cc, i64 %m, i32 0
  %si = getelementptr inbounds { double, double }, ptr %cc, i64 %m, i32 1
  %vr = load double, ptr %sr, align 8
  %vi = load double, ptr %si, align 8
  %a1 = fadd double %acc, %vr
  %acc.next = fadd double %a1, %vi
  %m.next = add nuw i64 %m, 1
  %summed = icmp eq i64 %m.next, %total
  br i1 %summed, label %done, label %sum

done:
  call void @free(ptr %cc)
  call void @free(ptr %ch)
  ret double %acc.next
}

define i32 @main() {
entry:
  %x = alloca [3 x double], align 8
  %dx = alloca [3 x double], align 8
  store double 5.000000e-01, ptr %x, align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  store double -1.000000e+00, ptr %x1, align 8
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  store double 2.000000e+00, ptr %x2, align 8
  call void @llvm.memset.p0.i64(ptr %dx, i8 0, i64 24, i1 false)
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @model, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 3)
  %d0 = load double, ptr %dx, align 8
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %d1 = load double, ptr %dx1, align 8
  %dx2 = getelementptr inbounds double, ptr %dx, i64 2
  %d2 = load double, ptr %dx2, align 8
  %e0 = call i32 (ptr, ...) @printf(ptr @.str, double %d0, double %d1, double %d2, double 8.000000e+00, double -4.000000e+00, double 2.000000e+01)
  ret i32 0
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; CHECK: dx 8.0 -4.0 20.0 expect 8.0 -4.0 20.0
