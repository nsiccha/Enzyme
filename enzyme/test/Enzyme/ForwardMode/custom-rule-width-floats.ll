; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S -o %t.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then %lli %t.ll | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/%v = fmul float %x, %x/%v = fmul float %x, %dx/" %s | not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=VALUE; fi

; A rule registered from C for one shadow returns two floats, which are one
; vector for the ABI: x^2 where x is positive, and the derivative. A function
; that Enzyme puts around it makes two values of that, after the branch. The
; first must not depend on the shadow (enzyme_width).

@__enzyme_register_derivative_sq = global [2 x ptr] [ptr @sq, ptr @sq_fwd]

@text = private constant [10 x i8] c"%g %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @__enzyme_fwddiff(...)

define internal float @sq(float %x) noinline {
entry:
  %is = fcmp ogt float %x, 0.000000e+00
  %r = fmul float %x, %x
  %y = select i1 %is, float %r, float 0.000000e+00
  ret float %y
}

define internal <2 x float> @sq_fwd(float %x, float %dx) {
entry:
  %is = fcmp ogt float %x, 0.000000e+00
  br i1 %is, label %positive, label %done

positive:
  %v = fmul float %x, %x
  %twice = fmul float %x, 2.000000e+00
  %d = fmul float %twice, %dx
  %r0 = insertelement <2 x float> poison, float %v, i64 0
  %r1 = insertelement <2 x float> %r0, float %d, i64 1
  br label %done

done:
  %r = phi <2 x float> [ zeroinitializer, %entry ], [ %r1, %positive ]
  ret <2 x float> %r
}

define internal void @f(ptr %x, ptr %y) {
entry:
  %v = load float, ptr %x, !tbaa !0
  %r = call float @sq(float %v)
  store float %r, ptr %y, !tbaa !0
  ret void
}

define i32 @main() {
entry:
  %x = alloca float
  %dx = alloca float
  %dx2 = alloca float
  %y = alloca float
  %dy = alloca float
  %dy2 = alloca float
  store float 3.000000e+00, ptr %x
  store float 1.000000e+00, ptr %dx
  store float 1.000000e+01, ptr %dx2
  store float 0.000000e+00, ptr %y
  store float 0.000000e+00, ptr %dy
  store float 0.000000e+00, ptr %dy2
  call void (...) @__enzyme_fwddiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  %fy = load float, ptr %y
  %y0 = fpext float %fy to double
  %fdy = load float, ptr %dy
  %g = fpext float %fdy to double
  %fdy2 = load float, ptr %dy2
  %g2 = fpext float %fdy2 to double
  %n = call i32 (ptr, ...) @printf(ptr @text, double %y0, double %g, double %g2)
  ret i32 0
}

!0 = !{!1, !1, i64 0}
!1 = !{!"float", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"C"}

; CHECK: 9 6 60

; VALUE: Enzyme: Cannot use the custom rule of sq for several shadows at once (enzyme_width).
; VALUE-NEXT: sq_fwd leaves something in the original result that depends on the shadow
