; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; The reverse of a block that the forward pass reached from one of several
; predecessors branches to the reverse of the predecessor it came from. Where
; the branch conditions cannot be recomputed, each predecessor stores its index
; in a cache, one slot per loop iteration, before its terminator.
;
; In @earlyarms two predecessors of %merge branch either to %merge or on to a
; later arm: %loop and %b1. An iteration that ends in %armD runs all three
; stores, with three different indices, into the same slot, and the reverse
; pass must read the last one. An invariant group on these stores and on the
; load would tell LLVM that they all carry one value, so it could replace the
; load by the store in %loop, the one that dominates it, once both addresses
; are the same value: in a first reverse iteration that loop unrolling peeled
; off, the derivative of every other arm was lost.
define double @earlyarms(double* noalias %x, i64* noalias %k, double %s, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %merge ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %merge ]
  %xi.ptr = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xi.ptr, align 8
  %t = fmul double %xi, %s
  %small = fcmp ult double %t, 0.000000e+00
  br i1 %small, label %merge, label %b1

b1:
  %ki.ptr = getelementptr inbounds i64, i64* %k, i64 %i
  %ki = load i64, i64* %ki.ptr, align 8
  %zero = icmp eq i64 %ki, 0
  %sq = fmul double %t, %t
  br i1 %zero, label %merge, label %b2

b2:
  %big = fcmp ult double %t, 3.300000e+01
  br i1 %big, label %armC, label %armD

armC:
  %vC = call double @llvm.exp.f64(double %t)
  br label %merge

armD:
  %vD = fmul double %sq, %t
  br label %merge

merge:
  %v = phi double [ %t, %loop ], [ %sq, %b1 ], [ %vC, %armC ], [ %vD, %armD ]
  %acc.next = fadd double %acc, %v
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

; In @latearms every predecessor of %merge branches to %merge only, so each
; iteration stores one index and the invariant group holds.
define double @latearms(double* noalias %x, i64* noalias %k, double %s, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %merge ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %merge ]
  %xi.ptr = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xi.ptr, align 8
  %t = fmul double %xi, %s
  %small = fcmp ult double %t, 0.000000e+00
  br i1 %small, label %armA, label %b1

armA:
  %vA = fmul double %t, 2.000000e+00
  br label %merge

b1:
  %ki.ptr = getelementptr inbounds i64, i64* %k, i64 %i
  %ki = load i64, i64* %ki.ptr, align 8
  %zero = icmp eq i64 %ki, 0
  %sq = fmul double %t, %t
  br i1 %zero, label %armB, label %b2

armB:
  %vB = fmul double %sq, 3.000000e+00
  br label %merge

b2:
  %big = fcmp ult double %t, 3.300000e+01
  br i1 %big, label %armC, label %armD

armC:
  %vC = call double @llvm.exp.f64(double %t)
  br label %merge

armD:
  %vD = fmul double %sq, %t
  br label %merge

merge:
  %v = phi double [ %vA, %armA ], [ %vB, %armB ], [ %vC, %armC ], [ %vD, %armD ]
  %acc.next = fadd double %acc, %v
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %acc.next
}

define void @test(double* %x, double* %dx, i64* %k, double %s, i64 %n) {
entry:
  %r0 = call double (...) @__enzyme_autodiff(double (double*, i64*, double, i64)* @earlyarms, metadata !"enzyme_dup", double* %x, double* %dx, metadata !"enzyme_const", i64* %k, double %s, i64 %n)
  %r1 = call double (...) @__enzyme_autodiff(double (double*, i64*, double, i64)* @latearms, metadata !"enzyme_dup", double* %x, double* %dx, metadata !"enzyme_const", i64* %k, double %s, i64 %n)
  ret void
}

declare double @llvm.exp.f64(double)
declare double @__enzyme_autodiff(...)

; Which index stands for which arm follows the order of the blocks in memory,
; so the checks leave the indices open.

; %loop and %b1 store on both of their paths, %armC and %armD store again: no
; store into either cache, and no load from it, carries an invariant group.
; CHECK-LABEL: define internal { double } @diffeearlyarms(
; CHECK: entry:
; CHECK:   %malloccall = tail call noalias nonnull {{.*}}@malloc(i64 %n), !enzyme_cache_alloc
; CHECK: loop:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK-NEXT:   br i1 %small, label %merge, label %b1
; CHECK: b1:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK-NEXT:   br i1 %zero, label %merge, label %b2
; CHECK: armC:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK-NEXT:   br label %merge
; CHECK: armD:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK-NEXT:   br label %merge
; CHECK: invertmerge:
; CHECK:   %[[phis:.+]] = load i8, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK:   %[[arm:.+]] = load i8, {{i8\*|ptr}} %{{[0-9]+}}, align 1{{$}}
; CHECK-NEXT:   switch i8 %[[arm]], label %invert

; Each predecessor of %merge in @latearms branches to %merge only: one store
; per cache and iteration, which keeps the invariant group of its cache, as
; does the load.
; CHECK-LABEL: define internal { double } @diffelatearms(
; CHECK: armA:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[phigroup:[0-9]+]]
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[armgroup:[0-9]+]]
; CHECK-NEXT:   br label %merge
; CHECK: armD:
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[phigroup]]
; CHECK:   store i8 {{[0-3]}}, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[armgroup]]
; CHECK-NEXT:   br label %merge
; CHECK: invertmerge:
; CHECK:   load i8, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[phigroup]]
; CHECK:   %[[arm2:.+]] = load i8, {{i8\*|ptr}} %{{[0-9]+}}, align 1, !invariant.group ![[armgroup]]
; CHECK-NEXT:   switch i8 %[[arm2]], label %invert
