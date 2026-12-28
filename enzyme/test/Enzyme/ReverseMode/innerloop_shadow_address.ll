; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; An inner loop looks for the next element whose mask is set, and the outer
; loop carries the pointer it loads there to its next iteration. The reverse
; pass computes the shadow of that pointer again. The index in its address is
; the one that the inner loop found in the previous iteration of the outer loop.

source_filename = "text"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define double @f(double** noalias nocapture readonly %xs, i8* noalias nocapture readonly %mask, i64 %n) {
entry:
  %v0 = load double*, double** %xs, align 8
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %found, %latch ]
  %v = phi double* [ %v0, %entry ], [ %w, %latch ]
  %r = phi double [ 0.000000e+00, %entry ], [ %r1, %latch ]
  %x = load double, double* %v, align 8
  %sq = fmul double %x, %x
  %r1 = fadd double %r, %sq
  br label %search

search:
  %j = phi i64 [ %i, %outer ], [ %found, %check ]
  %found = add nuw nsw i64 %j, 1
  %done = icmp eq i64 %found, %n
  br i1 %done, label %exit, label %check

check:
  %mp = getelementptr inbounds i8, i8* %mask, i64 %found
  %m = load i8, i8* %mp, align 1
  %filled = icmp ne i8 %m, 0
  br i1 %filled, label %latch, label %search

latch:
  %wp = getelementptr inbounds double*, double** %xs, i64 %found
  %w = load double*, double** %wp, align 8
  br label %outer

exit:
  ret double %r1
}

declare void @__enzyme_autodiff(...)

define void @df(double** %xs, double** %dxs, i8* %mask, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(double (double**, i8*, i64)* @f, metadata !"enzyme_dup", double** %xs, double** %dxs, metadata !"enzyme_const", i8* %mask, metadata !"enzyme_const", i64 %n)
  ret void
}

; CHECK: define internal void @diffef(

; The pointer itself:
; CHECK: invertouter_phirc:
; CHECK-NEXT:   %[[prev:.+]] = sub nuw i64 %"iv'ac.0", 1
; CHECK-NEXT:   %[[startp:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %[[starts:.+]], i64 %[[prev]]
; CHECK-NEXT:   %[[start:.+]] = load i64, {{(i64\*|ptr)}} %[[startp]]
; CHECK-NEXT:   %[[stepsp:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %[[steps:.+]], i64 %[[prev]]
; CHECK-NEXT:   %[[step:.+]] = load i64, {{(i64\*|ptr)}} %[[stepsp]]
; CHECK-NEXT:   %[[sum:.+]] = add nuw nsw i64 %[[start]], %[[step]]
; CHECK-NEXT:   %[[found:.+]] = add nuw nsw i64 %[[sum]], 1
; CHECK-NEXT:   getelementptr inbounds {{(double\*, double\*\*|ptr, ptr)}} %xs, i64 %[[found]]

; Its shadow, from the same index:
; CHECK: invertouter_phimerge_phirc:
; CHECK-NEXT:   %[[prev2:.+]] = sub nuw i64 %"iv'ac.0", 1
; CHECK-NEXT:   %[[startp2:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %[[starts]], i64 %[[prev2]]
; CHECK-NEXT:   %[[start2:.+]] = load i64, {{(i64\*|ptr)}} %[[startp2]]
; CHECK-NEXT:   %[[stepsp2:.+]] = getelementptr inbounds i64, {{(i64\*|ptr)}} %[[steps]], i64 %[[prev2]]
; CHECK-NEXT:   %[[step2:.+]] = load i64, {{(i64\*|ptr)}} %[[stepsp2]]
; CHECK-NEXT:   %[[sum2:.+]] = add nuw nsw i64 %[[start2]], %[[step2]]
; CHECK-NEXT:   %[[found2:.+]] = add nuw nsw i64 %[[sum2]], 1
; CHECK-NEXT:   %[[shadowp:.+]] = getelementptr inbounds {{(double\*, double\*\*|ptr, ptr)}} %"xs'", i64 %[[found2]]
; CHECK-NEXT:   load {{(double\*, double\*\*|ptr, ptr)}} %[[shadowp]]
