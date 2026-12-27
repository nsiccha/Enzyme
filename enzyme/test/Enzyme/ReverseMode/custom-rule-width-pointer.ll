; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=CALL; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e "s/^;SHARED;//" %s | not %opt %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s --check-prefix=SHARED; fi
; RUN: if [ %llvmver -ge 15 ]; then sed 's/call double %f(double %a, double %a)/fmul double %a, %a/' %s | %opt %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi

; A function with a custom rule that is called through a pointer, with two
; shadows (enzyme_width). Enzyme calls the rule once per shadow, as in a direct
; call. A rule for which that can be wrong (the second line) is an error here,
; too. Also if the program only stores the address (the third line), the passes
; for it take and return what belongs to a shadow as arrays.

; CALL: 9 | 6 | 24
; SHARED: Cannot use the custom rule of product for several shadows at once (enzyme_width).
; SHARED: The augmented forward pass product_aug reads and writes the global variable calls.

@calls = internal global double 0.000000e+00
@fmt = private unnamed_addr constant [13 x i8] c"%g | %g | %g\00"

@__enzyme_register_gradient_product = global [3 x ptr] [ptr @product, ptr @product_aug, ptr @product_rev]

define internal double @product(double %x, double %y) noinline {
  %r = fmul double %x, %y
  ret double %r
}

; A tape and the original value.
define internal { float, double } @product_aug(double %x, double %y) noinline {
;SHARED;  %before = load double, ptr @calls
;SHARED;  %after = fadd double %before, %x
;SHARED;  store double %after, ptr @calls
  %r = fmul double %x, %y
  %t = fptrunc double %y to float
  %a = insertvalue { float, double } undef, float %t, 0
  %b = insertvalue { float, double } %a, double %r, 1
  ret { float, double } %b
}

define internal { double, double } @product_rev(double %x, double %y, double %dr, float %tape) noinline {
  %t = fpext float %tape to double
  %dx = fmul double %dr, %t
  %dy = fmul double %dr, %x
  %a = insertvalue { double, double } undef, double %dx, 0
  %b = insertvalue { double, double } %a, double %dy, 1
  ret { double, double } %b
}

; *out = *x * *x, by the function in *slot
define internal void @f(ptr noalias %x, ptr noalias %slot, ptr noalias %out) noinline {
  %a = load double, ptr %x, !tbaa !0
  store ptr @product, ptr %slot, !tbaa !3
  %f = load volatile ptr, ptr %slot, !tbaa !3
  %r = call double %f(double %a, double %a)
  store double %r, ptr %out, !tbaa !0
  ret void
}

declare void @__enzyme_autodiff(...)

define void @df(ptr %x, ptr %x1, ptr %x2, ptr %slot, ptr %slot1, ptr %slot2, ptr %out, ptr %out1, ptr %out2) {
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i32 2, metadata !"enzyme_dup", ptr %x, ptr %x1, ptr %x2, metadata !"enzyme_dup", ptr %slot, ptr %slot1, ptr %slot2, metadata !"enzyme_dup", ptr %out, ptr %out1, ptr %out2)
  ret void
}

declare i32 @printf(ptr, ...)

define i32 @main() {
  %x = alloca double
  %x1 = alloca double
  %x2 = alloca double
  %slot = alloca ptr
  %slot1 = alloca ptr
  %slot2 = alloca ptr
  %out = alloca double
  %out1 = alloca double
  %out2 = alloca double
  store double 3.0, ptr %x
  store double 0.0, ptr %x1
  store double 0.0, ptr %x2
  store double 1.0, ptr %out1
  store double 4.0, ptr %out2
  call void @df(ptr %x, ptr %x1, ptr %x2, ptr %slot, ptr %slot1, ptr %slot2, ptr %out, ptr %out1, ptr %out2)
  %r = load double, ptr %out
  %r1 = load double, ptr %x1
  %r2 = load double, ptr %x2
  %p = call i32 (ptr, ...) @printf(ptr @fmt, double %r, double %r1, double %r2)
  ret i32 0
}

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"tbaa root"}
!3 = !{!4, !4, i64 0}
!4 = !{!"any pointer", !2, i64 0}

; CHECK: @"_enzyme_reverse2_product'" = internal constant { ptr, ptr } { ptr @anonaugment_product, ptr @anongradient_product }
; CHECK: store ptr @"_enzyme_reverse2_product'"
; CHECK: store ptr @"_enzyme_reverse2_product'"
; CHECK: define internal { ptr, double } @anonaugment_product(double %0, double %1)
; CHECK: call { [2 x float], double } @batchaugment_product(double %0, double %1)
; CHECK: define internal { [2 x double], [2 x double] } @anongradient_product(double %0, double %1, [2 x double] %2, ptr %3)
; CHECK: load [2 x float], ptr
; CHECK: call { [2 x double], [2 x double] } @batchgradient_product(double %0, double %1, [2 x double] %2, [2 x float] %{{[0-9]+}})
