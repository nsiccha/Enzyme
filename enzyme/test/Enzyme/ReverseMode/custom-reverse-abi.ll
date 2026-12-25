; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Custom reverse passes registered from C (__enzyme_register_gradient_<f>) for
; functions of floating-point arguments return one gradient per argument as a
; struct, and the C ABI returns that struct in whatever form the target gives
; it. Each gradient below is 100 times the derivative, so the printed results
; show that the registered pass ran.
;
; - @r2_grad returns { double, double }, the form Enzyme expects. Called with a
;   constant argument, first or second, the gradient Enzyme builds from it must
;   return only the active argument's gradient, in the caller's order.
; - @r3_grad returns three doubles through an sret pointer (x86-64).
; - @r2f_grad returns two floats as <2 x float> (x86-64), @r3f_grad three floats
;   as { <2 x float>, float } (x86-64), @r2w_grad two floats as one i64 (x86-64
;   Windows), @r2n_grad two doubles as a named struct (AArch64), @r2a_grad two
;   doubles as [2 x double] (PowerPC).

%struct.g3 = type { double, double, double }
%struct.g2n = type { double, double }

@__enzyme_register_gradient_r2 = global [3 x ptr] [ptr @r2, ptr @r2_aug, ptr @r2_grad]
@__enzyme_register_gradient_r3 = global [3 x ptr] [ptr @r3, ptr @r3_aug, ptr @r3_grad]
@__enzyme_register_gradient_r2f = global [3 x ptr] [ptr @r2f, ptr @r2f_aug, ptr @r2f_grad]
@__enzyme_register_gradient_r3f = global [3 x ptr] [ptr @r3f, ptr @r3f_aug, ptr @r3f_grad]
@__enzyme_register_gradient_r2w = global [3 x ptr] [ptr @r2w, ptr @r2w_aug, ptr @r2w_grad]
@__enzyme_register_gradient_r2n = global [3 x ptr] [ptr @r2n, ptr @r2n_aug, ptr @r2n_grad]
@__enzyme_register_gradient_r2a = global [3 x ptr] [ptr @r2a, ptr @r2a_aug, ptr @r2a_grad]

@fmt = private unnamed_addr constant [34 x i8] c"%f %f %f %f %f %f %f %f %f %f %f\0A\00"

define double @r2(double %x, double %y) #0 {
  %m = fmul double %x, %y
  ret double %m
}

define internal double @r2_aug(double %x, double %y) {
  %m = fmul double %x, %y
  ret double %m
}

define internal { double, double } @r2_grad(double %x, double %y, double %d) {
  %s = fmul double %d, 1.000000e+02
  %gx = fmul double %s, %y
  %gy = fmul double %s, %x
  %a = insertvalue { double, double } undef, double %gx, 0
  %b = insertvalue { double, double } %a, double %gy, 1
  ret { double, double } %b
}

define double @r3(double %x, double %y, double %z) #0 {
  %a = fmul double %x, %y
  %b = fmul double %a, %z
  ret double %b
}

define internal double @r3_aug(double %x, double %y, double %z) {
  %a = fmul double %x, %y
  %b = fmul double %a, %z
  ret double %b
}

define internal void @r3_grad(ptr sret(%struct.g3) %out, double %x, double %y, double %z, double %d) {
  %s = fmul double %d, 1.000000e+02
  %yz = fmul double %y, %z
  %xz = fmul double %x, %z
  %xy = fmul double %x, %y
  %gx = fmul double %s, %yz
  %gy = fmul double %s, %xz
  %gz = fmul double %s, %xy
  %p1 = getelementptr inbounds %struct.g3, ptr %out, i64 0, i32 1
  %p2 = getelementptr inbounds %struct.g3, ptr %out, i64 0, i32 2
  store double %gx, ptr %out
  store double %gy, ptr %p1
  store double %gz, ptr %p2
  ret void
}

define float @r2f(float %x, float %y) #0 {
  %m = fmul float %x, %y
  ret float %m
}

define internal float @r2f_aug(float %x, float %y) {
  %m = fmul float %x, %y
  ret float %m
}

define internal <2 x float> @r2f_grad(float %x, float %y, float %d) {
  %s = fmul float %d, 1.000000e+02
  %gx = fmul float %s, %y
  %gy = fmul float %s, %x
  %a = insertelement <2 x float> undef, float %gx, i64 0
  %b = insertelement <2 x float> %a, float %gy, i64 1
  ret <2 x float> %b
}

define float @r3f(float %x, float %y, float %z) #0 {
  %a = fmul float %x, %y
  %b = fmul float %a, %z
  ret float %b
}

define internal float @r3f_aug(float %x, float %y, float %z) {
  %a = fmul float %x, %y
  %b = fmul float %a, %z
  ret float %b
}

define internal { <2 x float>, float } @r3f_grad(float %x, float %y, float %z, float %d) {
  %s = fmul float %d, 1.000000e+02
  %yz = fmul float %y, %z
  %xz = fmul float %x, %z
  %xy = fmul float %x, %y
  %gx = fmul float %s, %yz
  %gy = fmul float %s, %xz
  %gz = fmul float %s, %xy
  %v0 = insertelement <2 x float> undef, float %gx, i64 0
  %v1 = insertelement <2 x float> %v0, float %gy, i64 1
  %a = insertvalue { <2 x float>, float } undef, <2 x float> %v1, 0
  %b = insertvalue { <2 x float>, float } %a, float %gz, 1
  ret { <2 x float>, float } %b
}

define float @r2w(float %x, float %y) #0 {
  %m = fmul float %x, %y
  ret float %m
}

define internal float @r2w_aug(float %x, float %y) {
  %m = fmul float %x, %y
  ret float %m
}

define internal i64 @r2w_grad(float %x, float %y, float %d) {
  %s = fmul float %d, 1.000000e+02
  %gx = fmul float %s, %y
  %gy = fmul float %s, %x
  %ix = bitcast float %gx to i32
  %iy = bitcast float %gy to i32
  %lx = zext i32 %ix to i64
  %ly = zext i32 %iy to i64
  %hy = shl i64 %ly, 32
  %r = or i64 %hy, %lx
  ret i64 %r
}

define double @r2n(double %x, double %y) #0 {
  %m = fmul double %x, %y
  ret double %m
}

define internal double @r2n_aug(double %x, double %y) {
  %m = fmul double %x, %y
  ret double %m
}

define internal %struct.g2n @r2n_grad(double %x, double %y, double %d) {
  %s = fmul double %d, 1.000000e+02
  %gx = fmul double %s, %y
  %gy = fmul double %s, %x
  %a = insertvalue %struct.g2n undef, double %gx, 0
  %b = insertvalue %struct.g2n %a, double %gy, 1
  ret %struct.g2n %b
}

define double @r2a(double %x, double %y) #0 {
  %m = fmul double %x, %y
  ret double %m
}

define internal double @r2a_aug(double %x, double %y) {
  %m = fmul double %x, %y
  ret double %m
}

define internal [2 x double] @r2a_grad(double %x, double %y, double %d) {
  %s = fmul double %d, 1.000000e+02
  %gx = fmul double %s, %y
  %gy = fmul double %s, %x
  %a = insertvalue [2 x double] undef, double %gx, 0
  %b = insertvalue [2 x double] %a, double %gy, 1
  ret [2 x double] %b
}

; Callers. %c is passed as enzyme_const.
define double @const_second(double %x, double %c) {
  %r = call double @r2(double %x, double %c)
  ret double %r
}

define double @const_first(double %x, double %c) {
  %r = call double @r2(double %c, double %x)
  ret double %r
}

; The square needs the call's value in the reverse pass.
define double @const_first_sq(double %x, double %c) {
  %r = call double @r2(double %c, double %x)
  %s = fmul double %r, %r
  ret double %s
}

define double @three(double %x) {
  %r = call double @r3(double %x, double %x, double %x)
  ret double %r
}

define double @three_const(double %x, double %c) {
  %r = call double @r3(double %x, double %c, double %x)
  ret double %r
}

define float @f2(float %x) {
  %r = call float @r2f(float %x, float %x)
  ret float %r
}

define float @f2_const(float %x, float %c) {
  %r = call float @r2f(float %c, float %x)
  ret float %r
}

define float @f3(float %x) {
  %r = call float @r3f(float %x, float %x, float %x)
  ret float %r
}

define float @w2(float %x) {
  %r = call float @r2w(float %x, float %x)
  ret float %r
}

define double @n2(double %x) {
  %r = call double @r2n(double %x, double %x)
  ret double %r
}

define double @a2(double %x) {
  %r = call double @r2a(double %x, double %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)
declare float @__enzyme_autodiff_f(...)
declare i32 @printf(ptr, ...)

define i32 @main() {
  %d1 = call double (...) @__enzyme_autodiff(ptr @const_second, double 1.500000e+00, metadata !"enzyme_const", double 7.500000e-01)
  %d2 = call double (...) @__enzyme_autodiff(ptr @const_first, double 1.500000e+00, metadata !"enzyme_const", double 7.500000e-01)
  %d3 = call double (...) @__enzyme_autodiff(ptr @const_first_sq, double 1.500000e+00, metadata !"enzyme_const", double 7.500000e-01)
  %d4 = call double (...) @__enzyme_autodiff(ptr @three, double 1.500000e+00)
  %d5 = call double (...) @__enzyme_autodiff(ptr @three_const, double 1.500000e+00, metadata !"enzyme_const", double 7.500000e-01)
  %f6 = call float (...) @__enzyme_autodiff_f(ptr @f2, float 1.500000e+00)
  %f7 = call float (...) @__enzyme_autodiff_f(ptr @f2_const, float 1.500000e+00, metadata !"enzyme_const", float 7.500000e-01)
  %f8 = call float (...) @__enzyme_autodiff_f(ptr @f3, float 1.500000e+00)
  %f9 = call float (...) @__enzyme_autodiff_f(ptr @w2, float 1.500000e+00)
  %d10 = call double (...) @__enzyme_autodiff(ptr @n2, double 1.500000e+00)
  %d11 = call double (...) @__enzyme_autodiff(ptr @a2, double 1.500000e+00)
  %d6 = fpext float %f6 to double
  %d7 = fpext float %f7 to double
  %d8 = fpext float %f8 to double
  %d9 = fpext float %f9 to double
  %p = call i32 (ptr, ...) @printf(ptr @fmt, double %d1, double %d2, double %d3, double %d4, double %d5, double %d6, double %d7, double %d8, double %d9, double %d10, double %d11)
  ret i32 0
}

attributes #0 = { noinline }

; Derivatives at x = 1.5, c = 0.75: 100 c, 100 c, 100 (2 c x) c, 300 x^2,
; 200 c x, 200 x, 100 c, 300 x^2, 200 x, 200 x, 200 x.
; EXEC: 75.000000 75.000000 168.750000 675.000000 225.000000 300.000000 75.000000 675.000000 300.000000 300.000000 300.000000

; A constant argument: only the active argument's gradient, in its position.
; CHECK: define internal { double } @fixgradient_r2{{.*}}(double %arg0, double %arg1, double %postarg0)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call { double, double } @r2_grad(double %arg0, double %arg1, double %postarg0)
; CHECK-NEXT:   %1 = extractvalue { double, double } %0, 0
; CHECK-NEXT:   %2 = insertvalue { double } undef, double %1, 0
; CHECK-NEXT:   ret { double } %2

; CHECK: define internal { double } @fixgradient_r2{{.*}}(double %arg0, double %arg1, double %postarg0)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call { double, double } @r2_grad(double %arg0, double %arg1, double %postarg0)
; CHECK-NEXT:   %1 = extractvalue { double, double } %0, 1
; CHECK-NEXT:   %2 = insertvalue { double } undef, double %1, 0
; CHECK-NEXT:   ret { double } %2

; The sret pointer becomes a returned value, then the named struct a literal one.
; CHECK: define internal %struct.g3 @fixgradient_r3_grad(double %arg0, double %arg1, double %arg2, double %arg3)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = alloca %struct.g3
; CHECK-NEXT:   call void @r3_grad(ptr sret(%struct.g3) %0, double %arg0, double %arg1, double %arg2, double %arg3)
; CHECK-NEXT:   %1 = load %struct.g3, ptr %0
; CHECK-NEXT:   ret %struct.g3 %1

; CHECK: define internal { double, double, double } @fixgradient_r3.{{[0-9]+}}(double %arg0, double %arg1, double %arg2, double %arg3)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call %struct.g3 @fixgradient_r3_grad(double %arg0, double %arg1, double %arg2, double %arg3)
; CHECK-NEXT:   %1 = extractvalue %struct.g3 %0, 0
; CHECK-NEXT:   %2 = insertvalue { double, double, double } undef, double %1, 0

; A constant second argument of three: the gradients of the first and third.
; CHECK: define internal { double, double } @fixgradient_r3.{{[0-9]+}}(double %arg0, double %arg1, double %arg2, double %postarg0)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call { double, double, double } @fixgradient_r3.{{[0-9]+}}(double %arg0, double %arg1, double %arg2, double %postarg0)
; CHECK-NEXT:   %1 = extractvalue { double, double, double } %0, 0
; CHECK-NEXT:   %2 = insertvalue { double, double } undef, double %1, 0
; CHECK-NEXT:   %3 = extractvalue { double, double, double } %0, 2
; CHECK-NEXT:   %4 = insertvalue { double, double } %2, double %3, 1
; CHECK-NEXT:   ret { double, double } %4

; <2 x float> is stored and read back as { float, float }.
; CHECK: define internal { float, float } @fixgradient_r2f.{{[0-9]+}}(float %arg0, float %arg1, float %arg2)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call <2 x float> @r2f_grad(float %arg0, float %arg1, float %arg2)
; CHECK-NEXT:   %1 = alloca <2 x float>
; CHECK-NEXT:   store <2 x float> %0, ptr %1
; CHECK-NEXT:   %2 = load { float, float }, ptr %1
; CHECK-NEXT:   ret { float, float } %2
