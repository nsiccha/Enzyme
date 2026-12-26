; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Forward rules registered from C for one shadow
; (__enzyme_register_derivative_<f>), used for several shadows at once
; (enzyme_width). Enzyme calls the rule once per shadow. @mul takes pointers and
; a number, which is also constant in one call; @sq returns the result and its
; derivative.

@__enzyme_register_derivative_mul = global [2 x ptr] [ptr @mul, ptr @mul_fwd]
@__enzyme_register_derivative_sq = global [2 x ptr] [ptr @sq, ptr @sq_fwd]

@fmt = private unnamed_addr constant [32 x i8] c"%g %g %g | %g %g %g | %g %g %g\0A\00"

define internal void @mul(double %a, ptr %s, ptr %out) {
entry:
  %x = load double, ptr %s
  %y = fmul double %a, %x
  store double %y, ptr %out
  ret void
}

define internal void @mul_fwd(double %a, double %da, ptr noalias %s, ptr %ds, ptr noalias %out, ptr %dout) {
entry:
  %x = load double, ptr %s
  %y = fmul double %a, %x
  store double %y, ptr %out
  %dx = load double, ptr %ds
  %t0 = fmul double %da, %x
  %t1 = fmul double %a, %dx
  %dy = fadd double %t0, %t1
  store double %dy, ptr %dout
  ret void
}

define internal double @sq(double %x) {
entry:
  %y = fmul double %x, %x
  ret double %y
}

define internal { double, double } @sq_fwd(double %x, double %dx) {
entry:
  %y = fmul double %x, %x
  %x2 = fmul double %x, 2.000000e+00
  %dy = fmul double %x2, %dx
  %r0 = insertvalue { double, double } undef, double %y, 0
  %r1 = insertvalue { double, double } %r0, double %dy, 1
  ret { double, double } %r1
}

; o = [x0 x1, 4 x1, x0^2 x1]
define internal void @f(ptr %q, ptr %o) {
entry:
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %o1 = getelementptr inbounds double, ptr %o, i64 1
  %o2 = getelementptr inbounds double, ptr %o, i64 2
  %x = load double, ptr %q
  %y = load double, ptr %q1
  call void @mul(double %x, ptr %q1, ptr %o)
  call void @mul(double 4.000000e+00, ptr %q1, ptr %o1)
  %s = call double @sq(double %x)
  %sy = fmul double %s, %y
  store double %sy, ptr %o2
  ret void
}

define i32 @main() {
entry:
  %q = alloca [2 x double]
  %o = alloca [3 x double]
  %a = alloca [2 x double]
  %b = alloca [2 x double]
  %oa = alloca [3 x double]
  %ob = alloca [3 x double]
  store [2 x double] [double 2.000000e+00, double 3.000000e+00], ptr %q
  store [2 x double] [double 1.000000e+00, double 0.000000e+00], ptr %a
  store [2 x double] [double 1.000000e+01, double 1.000000e+00], ptr %b
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %q, ptr %a, ptr %b, metadata !"enzyme_dup", ptr %o, ptr %oa, ptr %ob)
  %o1p = getelementptr inbounds double, ptr %o, i64 1
  %o2p = getelementptr inbounds double, ptr %o, i64 2
  %a1p = getelementptr inbounds double, ptr %oa, i64 1
  %a2p = getelementptr inbounds double, ptr %oa, i64 2
  %b1p = getelementptr inbounds double, ptr %ob, i64 1
  %b2p = getelementptr inbounds double, ptr %ob, i64 2
  %o0 = load double, ptr %o
  %o1 = load double, ptr %o1p
  %o2 = load double, ptr %o2p
  %a0 = load double, ptr %oa
  %a1 = load double, ptr %a1p
  %a2 = load double, ptr %a2p
  %b0 = load double, ptr %ob
  %b1 = load double, ptr %b1p
  %b2 = load double, ptr %b2p
  %r = call i32 (ptr, ...) @printf(ptr @fmt, double %o0, double %o1, double %o2, double %a0, double %a1, double %a2, double %b0, double %b1, double %b2)
  ret i32 0
}

declare i32 @printf(ptr, ...)
declare void @__enzyme_fwddiff(...)

; CHECK: define internal { double, [2 x double] } @batchderivative_sq(double %0, [2 x double] %1)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[d0:.+]] = extractvalue [2 x double] %1, 0
; CHECK-NEXT:   %[[r0:.+]] = call { double, double } @sq_fwd(double %0, double %[[d0]])
; CHECK-NEXT:   %[[s0:.+]] = extractvalue { double, double } %[[r0]], 1
; CHECK-NEXT:   %[[i0:.+]] = insertvalue [2 x double] undef, double %[[s0]], 0
; CHECK-NEXT:   %[[d1:.+]] = extractvalue [2 x double] %1, 1
; CHECK-NEXT:   %[[r1:.+]] = call { double, double } @sq_fwd(double %0, double %[[d1]])
; CHECK-NEXT:   %[[p:.+]] = extractvalue { double, double } %[[r1]], 0
; CHECK-NEXT:   %[[s1:.+]] = extractvalue { double, double } %[[r1]], 1
; CHECK-NEXT:   %[[i1:.+]] = insertvalue [2 x double] %[[i0]], double %[[s1]], 1
; CHECK-NEXT:   %[[u0:.+]] = insertvalue { double, [2 x double] } undef, double %[[p]], 0
; CHECK-NEXT:   %[[u1:.+]] = insertvalue { double, [2 x double] } %[[u0]], [2 x double] %[[i1]], 1
; CHECK-NEXT:   ret { double, [2 x double] } %[[u1]]
; CHECK-NEXT: }

; EXEC: 6 12 12 | 3 0 12 | 32 4 124
