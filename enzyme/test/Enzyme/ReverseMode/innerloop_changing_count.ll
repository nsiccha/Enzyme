; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; The number of iterations of the inner loop differs between those of the outer
; loop. Its last index leads to the pointer that the outer loop carries to its
; next iteration. The reverse pass computes that pointer and its shadow again,
; from the number of iterations in the previous iteration of the outer loop.

source_filename = "text"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define double @f(double** noalias nocapture readonly %xs, i64* noalias nocapture readonly %n, i64 %m) {
entry:
  %v0 = load double*, double** %xs, align 8
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i1, %latch ]
  %v = phi double* [ %v0, %entry ], [ %w, %latch ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r1, %latch ]
  %x = load double, double* %v, align 8
  %sq = fmul double %x, %x
  %r1 = fadd double %r, %sq
  %np = getelementptr inbounds i64, i64* %n, i64 %i
  %k = load i64, i64* %np, align 8
  br label %count

count:
  %j = phi i64 [ 0, %outer ], [ %j1, %count ]
  %j1 = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %j1, %k
  br i1 %done, label %latch, label %count

latch:
  %jl = phi i64 [ %j, %count ]
  %wp = getelementptr inbounds double*, double** %xs, i64 %jl
  %w = load double*, double** %wp, align 8
  %i1 = add nuw nsw i64 %i, 1
  %end = icmp eq i64 %i1, %m
  br i1 %end, label %exit, label %outer

exit:
  ret double %r1
}

declare void @__enzyme_autodiff(...)

define void @df(double** %xs, double** %dxs, i64* %n, i64 %m) {
entry:
  call void (...) @__enzyme_autodiff(double (double**, i64*, i64)* @f, metadata !"enzyme_dup", double** %xs, double** %dxs, metadata !"enzyme_const", i64* %n, metadata !"enzyme_const", i64 %m)
  ret void
}

; CHECK: define internal void @diffef(

; The pointer itself:
; CHECK: invertouter_phirc:
; CHECK-NEXT:   %[[prev:.+]] = sub nuw i64 %"iv'ac.0", 1
; CHECK-NEXT:   %[[np:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %n, i64 %[[prev]]
; CHECK-NEXT:   %[[k:.+]] = load i64, {{(i64\*|ptr)}} %[[np]]
; CHECK-NEXT:   %[[last:.+]] = add i64 %[[k]], -1
; CHECK-NEXT:   getelementptr inbounds {{(double\*, double\*\*|ptr, ptr)}} %xs, i64 %[[last]]

; Its shadow, from the same index:
; CHECK: invertouter_phimerge_phirc:
; CHECK-NEXT:   %[[prev2:.+]] = sub nuw i64 %"iv'ac.0", 1
; CHECK-NEXT:   %[[np2:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %n, i64 %[[prev2]]
; CHECK-NEXT:   %[[k2:.+]] = load i64, {{(i64\*|ptr)}} %[[np2]]
; CHECK-NEXT:   %[[last2:.+]] = add i64 %[[k2]], -1
; CHECK-NEXT:   %[[shadowp:.+]] = getelementptr inbounds {{(double\*, double\*\*|ptr, ptr)}} %"xs'", i64 %[[last2]]
; CHECK-NEXT:   load {{(double\*, double\*\*|ptr, ptr)}} %[[shadowp]]
