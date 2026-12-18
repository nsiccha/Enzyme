; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s --check-prefix=INPLACE < %t
; RUN: %FileCheck %s --check-prefix=STENCIL < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; Both loops are annotated parallel, as Julia annotates a `@simd ivdep` loop: no
; two iterations access the same memory unless both only read it. The reverse of
; @inplace, whose iterations each read their own element, is parallel too, so
; that LLVM need not check at run time whether the adjoints of x and y overlap,
; which fails when they are one array. Two iterations of @stencil read x[i + 1],
; and their reverses both add into its adjoint, so its reverse stays sequential.

declare double @__enzyme_autodiff(i8*, ...)
declare void @__enzyme_autodiff_void(i8*, ...)

define void @inplace(double* %y, double* %x, double %b, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp, !llvm.mem.parallel_loop_access !0
  %s = fadd double %xi, %b
  %sq = fmul double %s, %s
  %yp = getelementptr inbounds double, double* %y, i64 %i
  store double %sq, double* %yp, !llvm.mem.parallel_loop_access !0
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !llvm.loop !0
exit:
  ret void
}

define void @stencil(double* %y, double* %x, i64 %n) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add nuw i64 %i, 1
  %xp = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xp, !llvm.mem.parallel_loop_access !2
  %xq = getelementptr inbounds double, double* %x, i64 %next
  %xn = load double, double* %xq, !llvm.mem.parallel_loop_access !2
  %p = fmul double %xi, %xn
  %yp = getelementptr inbounds double, double* %y, i64 %i
  store double %p, double* %yp, !llvm.mem.parallel_loop_access !2
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop, !llvm.loop !2
exit:
  ret void
}

; In place, x = y = [1, 2, 3, 4], b = 0.5 and seeds 1: y[i] = (x[i] + b)^2, the
; adjoint of y[i] becomes 2 (x[i] + b), and db = 24.
define i1 @check_inplace() noinline {
entry:
  %v = alloca [4 x double]
  %dv = alloca [4 x double]
  store [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0], [4 x double]* %v
  store [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0], [4 x double]* %dv
  %vp = getelementptr [4 x double], [4 x double]* %v, i64 0, i64 0
  %dvp = getelementptr [4 x double], [4 x double]* %dv, i64 0, i64 0
  %g = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (void (double*, double*, double, i64)* @inplace to i8*), double* %vp, double* %dvp, double* %vp, double* %dvp, double 0.5, i64 4)
  %okb = fcmp oeq double %g, 24.0
  %v3p = getelementptr [4 x double], [4 x double]* %v, i64 0, i64 3
  %v3 = load double, double* %v3p
  %oky = fcmp oeq double %v3, 20.25
  %dv3p = getelementptr [4 x double], [4 x double]* %dv, i64 0, i64 3
  %dv3 = load double, double* %dv3p
  %okd = fcmp oeq double %dv3, 9.0
  %ok1 = and i1 %okb, %oky
  %ok = and i1 %ok1, %okd
  ret i1 %ok
}

; x = [1, 2, 3, 4, 5] and seeds 1: dx[i] = x[i + 1] + x[i - 1], dx = [2, 4, 6, 8, 4].
define i1 @check_stencil() noinline {
entry:
  %x = alloca [5 x double]
  %dx = alloca [5 x double]
  %y = alloca [4 x double]
  %dy = alloca [4 x double]
  store [5 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0], [5 x double]* %x
  store [5 x double] zeroinitializer, [5 x double]* %dx
  store [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0], [4 x double]* %dy
  %xp = getelementptr [5 x double], [5 x double]* %x, i64 0, i64 0
  %dxp = getelementptr [5 x double], [5 x double]* %dx, i64 0, i64 0
  %yp = getelementptr [4 x double], [4 x double]* %y, i64 0, i64 0
  %dyp = getelementptr [4 x double], [4 x double]* %dy, i64 0, i64 0
  call void (i8*, ...) @__enzyme_autodiff_void(i8* bitcast (void (double*, double*, i64)* @stencil to i8*), double* %yp, double* %dyp, double* %xp, double* %dxp, i64 4)
  %d1p = getelementptr [5 x double], [5 x double]* %dx, i64 0, i64 1
  %d1 = load double, double* %d1p
  %d4p = getelementptr [5 x double], [5 x double]* %dx, i64 0, i64 4
  %d4 = load double, double* %d4p
  %ok1 = fcmp oeq double %d1, 4.0
  %ok4 = fcmp oeq double %d4, 4.0
  %ok = and i1 %ok1, %ok4
  ret i1 %ok
}

define i32 @main() {
  %a = call i1 @check_inplace()
  %b = call i1 @check_stencil()
  %ok = and i1 %a, %b
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}

!0 = distinct !{!0}
!2 = distinct !{!2}

; INPLACE-LABEL: define internal {{.*}} @diffeinplace(
; INPLACE: store double 0.000000e+00, double* %"yp'ipg_unwrap"{{.*}}, !llvm.access.group ![[GROUP:[0-9]+]]
; INPLACE: store double %{{[0-9]+}}, double* %"xp'ipg_unwrap"{{.*}}, !llvm.access.group ![[GROUP]]
; INPLACE: br label %invertloop, !llvm.loop ![[LOOP:[0-9]+]]
; INPLACE: ![[LOOP]] = distinct !{![[LOOP]], ![[PARALLEL:[0-9]+]]}
; INPLACE: ![[PARALLEL]] = !{!"llvm.loop.parallel_accesses", ![[GROUP]]}

; STENCIL-LABEL: define internal {{.*}} @diffestencil{{(\.stackargs)?}}(
; STENCIL-NOT: llvm.access.group
; STENCIL: {{^}}}
