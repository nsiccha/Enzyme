; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%v = \(.*\) i64 0/%v = \1 i64 1/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=VALUE; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%b = \(.*\) %double, i64 1/%b = \1 %dx, i64 0/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=VALUE; fi

; A rule registered from C for one shadow returns the value x^2 and the
; derivative. LLVM has made one multiplication of both. The value is one element
; of that, and does not depend on the shadow (enzyme_width).

@__enzyme_register_derivative_sq = global [2 x ptr] [ptr @sq, ptr @sq_fwd]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @__enzyme_fwddiff(...)

define internal double @sq(double %x) noinline {
entry:
  %r = fmul double %x, %x
  ret double %r
}

; { x * x, 2 x * dx }
define internal { double, double } @sq_fwd(double %x, double %dx) {
entry:
  %double = fmul double %x, 2.000000e+00
  %a0 = insertelement <2 x double> poison, double %x, i64 0
  %both = insertelement <2 x double> %a0, double %dx, i64 1
  %b0 = shufflevector <2 x double> %a0, <2 x double> poison, <2 x i32> <i32 0, i32 0>
  %b = insertelement <2 x double> %b0, double %double, i64 1
  %all = fmul <2 x double> %both, %b
  %v = extractelement <2 x double> %all, i64 0
  %d = extractelement <2 x double> %all, i64 1
  %r0 = insertvalue { double, double } poison, double %v, 0
  %r1 = insertvalue { double, double } %r0, double %d, 1
  ret { double, double } %r1
}

define internal void @f(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x, !tbaa !0
  %r = call double @sq(double %v)
  store double %r, ptr %y, !tbaa !0
  ret void
}

define i32 @main() {
entry:
  %x = alloca double
  %dx = alloca double
  %dx2 = alloca double
  %y = alloca double
  %dy = alloca double
  %dy2 = alloca double
  store double 3.000000e+00, ptr %x
  store double 1.000000e+00, ptr %dx
  store double 1.000000e+01, ptr %dx2
  store double 0.000000e+00, ptr %y
  store double 0.000000e+00, ptr %dy
  store double 0.000000e+00, ptr %dy2
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  %y0 = load double, ptr %y
  %g = load double, ptr %dy
  %g2 = load double, ptr %dy2
  %n = call i32 (ptr, ...) @printf(ptr @text, double %y0, double %g, double %g2)
  ret i32 0
}

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"C"}

; CHECK: 9 6 60

; VALUE: Enzyme: Cannot use the custom rule of sq for several shadows at once (enzyme_width).
; VALUE-NEXT: sq_fwd leaves something in the original result that depends on the shadow
