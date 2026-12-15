; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; A reassociable sum of exp(+-(a + b * x[i])), where exp is a call of a known
; math function, as Julia emits it: "enzyme_math"="exp", reading no memory,
; and not nounwind, because a Julia math function may throw a domain error.
; The adjoint sums of the invariant scalars a and b are reassociable like those
; of an inlined arithmetic term. The select that picks the sign makes their
; contributions strong zeros, and each sum stays an fadd of a select rather
; than a select of fadds, the form LLVM vectorizes as a reduction.

; The same holds for a sum of plain arithmetic terms, where the permission
; held already but the select of b's sum kept LLVM from vectorizing it.

; CHECK-LABEL: define internal {{.*}} @diffepoly(
; CHECK: invertloop:
; CHECK-NOT: select {{.*}}%"b'de
; CHECK: fadd reassoc nsz contract double %"b'de.0"
; CHECK-NOT: select {{.*}}%"b'de
; CHECK: }

; CHECK-LABEL: define internal {{.*}} @diffesum(
; CHECK: invertloop:
; CHECK-NOT: select {{.*}}%"{{a|b}}'de
; CHECK: fadd reassoc nsz contract double %"a'de.0"
; CHECK-NOT: select {{.*}}%"{{a|b}}'de
; CHECK: fadd reassoc nsz contract double %"b'de.0"
; CHECK-NOT: select {{.*}}%"{{a|b}}'de
; CHECK: }

%pair = type { double, double }

declare %pair @__enzyme_autodiff(i8*, ...)
declare double @llvm.exp.f64(double)
declare double @llvm.fabs.f64(double)

define double @julia_exp(double %x) #0 {
  %e = call double @llvm.exp.f64(double %x)
  ret double %e
}

define double @sum(double %a, double %b, double* %x, i8* %flip, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp
  %fp = getelementptr inbounds i8, i8* %flip, i64 %i
  %fb = load i8, i8* %fp
  %f = trunc i8 %fb to i1
  %bx = fmul double %b, %xi
  %z = fadd double %a, %bx
  %nz = fneg double %z
  %w = select i1 %f, double %nz, double %z
  %e = call double @julia_exp(double %w)
  %s.next = fadd reassoc double %s, %e
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %s.next
}

define double @poly(double %a, double %b, double* %x, i8* %flip, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp
  %fp = getelementptr inbounds i8, i8* %flip, i64 %i
  %fb = load i8, i8* %fp
  %f = trunc i8 %fb to i1
  %bx = fmul double %b, %xi
  %z = fadd double %a, %bx
  %nz = fneg double %z
  %w = select i1 %f, double %nz, double %z
  %ww = fmul double %w, %w
  %s.next = fadd reassoc double %s, %ww
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret double %s.next
}

define %pair @d_poly(double %a, double %b, double* %x, i8* %flip, i64 %n) noinline {
  %g = call %pair (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double*, i8*, i64)* @poly to i8*), double %a, double %b, metadata !"enzyme_const", double* %x, metadata !"enzyme_const", i8* %flip, i64 %n)
  ret %pair %g
}

define %pair @d_sum(double %a, double %b, double* %x, i8* %flip, i64 %n) noinline {
  %g = call %pair (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double*, i8*, i64)* @sum to i8*), double %a, double %b, metadata !"enzyme_const", double* %x, metadata !"enzyme_const", i8* %flip, i64 %n)
  ret %pair %g
}

; d/da = sum(+-exp(+-z)), d/db = sum(+-x[i] exp(+-z)), z = a + b x[i], with
; x = (0.5, -1, 2) and the sign flipped for the second term only.
define i32 @main() {
  %x = alloca [3 x double]
  %flip = alloca [3 x i8]
  %x0 = getelementptr [3 x double], [3 x double]* %x, i64 0, i64 0
  %x1 = getelementptr [3 x double], [3 x double]* %x, i64 0, i64 1
  %x2 = getelementptr [3 x double], [3 x double]* %x, i64 0, i64 2
  store double 0.5, double* %x0
  store double -1.0, double* %x1
  store double 2.0, double* %x2
  %f0 = getelementptr [3 x i8], [3 x i8]* %flip, i64 0, i64 0
  %f1 = getelementptr [3 x i8], [3 x i8]* %flip, i64 0, i64 1
  %f2 = getelementptr [3 x i8], [3 x i8]* %flip, i64 0, i64 2
  store i8 0, i8* %f0
  store i8 1, i8* %f1
  store i8 0, i8* %f2
  %g = call %pair @d_sum(double 0.25, double -0.5, double* %x0, i8* %f0, i64 3)
  %ga = extractvalue %pair %g, 0
  %gb = extractvalue %pair %g, 1
  ; z = (0, 0.75, -0.75): exp(0) - exp(-0.75) + exp(-0.75) = 1
  %ea = fsub double %ga, 1.0
  ; 0.5 exp(0) + exp(-0.75) + 2 exp(-0.75) = 0.5 + 3 exp(-0.75)
  %e75 = call double @llvm.exp.f64(double -0.75)
  %t3 = fmul double %e75, 3.0
  %wb = fadd double %t3, 0.5
  %eb = fsub double %gb, %wb
  %aa = call double @llvm.fabs.f64(double %ea)
  %ab = call double @llvm.fabs.f64(double %eb)
  %oka = fcmp olt double %aa, 1.0e-12
  %okb = fcmp olt double %ab, 1.0e-12
  %ok = and i1 %oka, %okb
  %p = call %pair @d_poly(double 0.25, double -0.5, double* %x0, i8* %f0, i64 3)
  ; w = (0, -0.75, -0.75), dw/da = (1, -1, 1), dw/db = (0.5, 1, 2):
  ; d/da = 2 (0 + 0.75 - 0.75) = 0, d/db = 2 (0 - 0.75 - 1.5) = -4.5
  %pa = extractvalue %pair %p, 0
  %pb = extractvalue %pair %p, 1
  %epb = fadd double %pb, 4.5
  %apa = call double @llvm.fabs.f64(double %pa)
  %apb = call double @llvm.fabs.f64(double %epb)
  %okpa = fcmp olt double %apa, 1.0e-12
  %okpb = fcmp olt double %apb, 1.0e-12
  %okp = and i1 %okpa, %okpb
  %all = and i1 %ok, %okp
  %rc = select i1 %all, i32 0, i32 1
  ret i32 %rc
}

attributes #0 = { noinline memory(none) willreturn "enzyme_math"="exp" }
