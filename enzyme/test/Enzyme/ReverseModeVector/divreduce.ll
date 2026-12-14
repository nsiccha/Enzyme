; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -simplifycfg -early-cse -instsimplify -correlated-propagation -adce -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg,early-cse,instsimplify,correlated-propagation,adce)" -S | FileCheck %s

; The running value of a loop that only divides it, reduce = reduce / A[i], has a
; fast reverse rule: the adjoint of %start is the adjoint of the result divided by
; the product of the divisors. With width 2 each direction is divided on its own.

define double @alldiv(double* nocapture readonly %A, i64 %N, double %start) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %reduce = phi double [ %start, %entry ], [ %div, %loop ]
  %gep = getelementptr inbounds double, double* %A, i64 %i
  %ld = load double, double* %gep, align 8
  %div = fdiv double %reduce, %ld
  %next = add nuw nsw i64 %i, 1
  %cmp = icmp eq i64 %next, %N
  br i1 %cmp, label %end, label %loop

end:
  ret double %div
}

define [2 x double] @main(double* %A, double* %dA1, double* %dA2, i64 %N, double %start) {
  %r = call [2 x double] (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double*, i64, double)* @alldiv to i8*), metadata !"enzyme_width", i64 2, double* %A, double* %dA1, double* %dA2, i64 %N, double %start)
  ret [2 x double] %r
}

declare [2 x double] @__enzyme_autodiff(i8*, ...)

; CHECK: define internal { [2 x double] } @diffe2alldiv(double* nocapture readonly %A, [2 x double*] %"A'", i64 %N, double %start, [2 x double] %differeturn)

; The forward loop keeps the product of the divisors.
; CHECK: loop:
; CHECK-NEXT:   %[[prod:[0-9]+]] = phi double [ 1.000000e+00, %entry ], [ %[[total:[0-9]+]], %loop ]
; CHECK:   %[[total]] = fmul double %[[prod]], %ld

; Each direction's adjoint is divided by the total product on its own.
; CHECK: invertloop:
; CHECK-NEXT:   %"div'de.0" = phi [2 x double] [ %{{[0-9]+}}, %incinvertloop ], [ %differeturn, %loop ]
; CHECK-NEXT:   %"iv'ac.0" = phi i64 [ %{{[0-9]+}}, %incinvertloop ], [ %0, %loop ]
; CHECK-NEXT:   %gep_unwrap = getelementptr inbounds double, double* %A, i64 %"iv'ac.0"
; CHECK-NEXT:   %ld_unwrap = load double, double* %gep_unwrap, align 8
; CHECK-NEXT:   %[[d0:[0-9]+]] = extractvalue [2 x double] %"div'de.0", 0
; CHECK-NEXT:   %[[q0:[0-9]+]] = fdiv fast double %[[d0]], %[[total]]
; CHECK-NEXT:   %[[m0:[0-9]+]] = fmul fast double %start, %[[q0]]
; CHECK-NEXT:   %[[n0:[0-9]+]] = fneg fast double %[[m0]]
; CHECK-NEXT:   %[[a0:[0-9]+]] = fdiv fast double %[[n0]], %ld_unwrap
; CHECK-NEXT:   %[[d1:[0-9]+]] = extractvalue [2 x double] %"div'de.0", 1
; CHECK-NEXT:   %[[q1:[0-9]+]] = fdiv fast double %[[d1]], %[[total]]
; CHECK-NEXT:   %[[m1:[0-9]+]] = fmul fast double %start, %[[q1]]
; CHECK-NEXT:   %[[n1:[0-9]+]] = fneg fast double %[[m1]]
; CHECK-NEXT:   %[[a1:[0-9]+]] = fdiv fast double %[[n1]], %ld_unwrap

; CHECK:   %[[first:[0-9]+]] = icmp eq i64 %"iv'ac.0", 0

; The adjoint of %start receives each quotient once, in the first iteration.
; CHECK:   %[[sp0:[0-9]+]] = getelementptr inbounds [2 x double], [2 x double]* %"start'de", i32 0, i32 0
; CHECK-NEXT:   %[[s0:[0-9]+]] = load double, double* %[[sp0]], align 8
; CHECK-NEXT:   %[[t0:[0-9]+]] = fadd fast double %[[s0]], %[[q0]]
; CHECK-NEXT:   %[[u0:[0-9]+]] = select fast i1 %[[first]], double %[[t0]], double %[[s0]]
; CHECK-NEXT:   store double %[[u0]], double* %[[sp0]], align 8
; CHECK-NEXT:   %[[sp1:[0-9]+]] = getelementptr inbounds [2 x double], [2 x double]* %"start'de", i32 0, i32 1
; CHECK-NEXT:   %[[s1:[0-9]+]] = load double, double* %[[sp1]], align 8
; CHECK-NEXT:   %[[t1:[0-9]+]] = fadd fast double %[[s1]], %[[q1]]
; CHECK-NEXT:   %[[u1:[0-9]+]] = select fast i1 %[[first]], double %[[t1]], double %[[s1]]
; CHECK-NEXT:   store double %[[u1]], double* %[[sp1]], align 8
; CHECK-NEXT:   br i1 %[[first]], label %invertentry, label %incinvertloop
