; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; y[i] = (x[i] + b)^2 has no sum of its own, and it writes memory. Its reverse
; sums into the adjoint of b. The front end marks the first loop "enzyme.simd",
; because its source lets sums over the iterations be reordered, so that adjoint
; sum may be reordered too. The second loop has no mark and keeps strict order.

; CHECK-LABEL: define internal {{.*}} @diffemarked(
; CHECK: invertloop:
; CHECK: fadd reassoc nsz contract double %"b'de.0"
; CHECK: }

; CHECK-LABEL: define internal {{.*}} @diffeunmarked(
; CHECK: invertloop:
; CHECK-NOT: reassoc
; CHECK: fadd nsz contract double %"b'de.0"
; CHECK-NOT: reassoc
; CHECK: }

declare double @__enzyme_autodiff(i8*, ...)

define void @marked(double* noalias %y, double* noalias %x, double %b, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp
  %s = fadd double %xi, %b
  %sq = fmul double %s, %s
  %yp = getelementptr inbounds double, double* %y, i64 %i
  store double %sq, double* %yp
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !llvm.loop !0
exit:
  ret void
}

define void @unmarked(double* noalias %y, double* noalias %x, double %b, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp
  %s = fadd double %xi, %b
  %sq = fmul double %s, %s
  %yp = getelementptr inbounds double, double* %y, i64 %i
  store double %sq, double* %yp
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; x = [1, 2, 3, 4], b = 0.5 and seeds 1 give dx[i] = 2 (x[i] + b), db = 24.
define i1 @check(i1 %isMarked) noinline {
entry:
  %x = alloca [4 x double]
  %dx = alloca [4 x double]
  %y = alloca [4 x double]
  %dy = alloca [4 x double]
  store [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0], [4 x double]* %x
  store [4 x double] zeroinitializer, [4 x double]* %dx
  store [4 x double] zeroinitializer, [4 x double]* %y
  store [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0], [4 x double]* %dy
  %xp = getelementptr [4 x double], [4 x double]* %x, i64 0, i64 0
  %dxp = getelementptr [4 x double], [4 x double]* %dx, i64 0, i64 0
  %yp = getelementptr [4 x double], [4 x double]* %y, i64 0, i64 0
  %dyp = getelementptr [4 x double], [4 x double]* %dy, i64 0, i64 0
  br i1 %isMarked, label %first, label %second
first:
  %g1 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (void (double*, double*, double, i64)* @marked to i8*), double* %yp, double* %dyp, double* %xp, double* %dxp, double 0.5, i64 4)
  br label %test
second:
  %g2 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (void (double*, double*, double, i64)* @unmarked to i8*), double* %yp, double* %dyp, double* %xp, double* %dxp, double 0.5, i64 4)
  br label %test
test:
  %g = phi double [ %g1, %first ], [ %g2, %second ]
  %okb = fcmp oeq double %g, 24.0
  %dx3p = getelementptr [4 x double], [4 x double]* %dx, i64 0, i64 3
  %dx3 = load double, double* %dx3p
  %okx = fcmp oeq double %dx3, 9.0
  %ok = and i1 %okb, %okx
  ret i1 %ok
}

define i32 @main() {
  %a = call i1 @check(i1 true)
  %b = call i1 @check(i1 false)
  %ok = and i1 %a, %b
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!0 = distinct !{!0, !1}
!1 = !{!"enzyme.simd"}
