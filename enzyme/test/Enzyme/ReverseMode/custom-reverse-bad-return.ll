; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The custom reverse pass of @rb, a function of two doubles, returns its two
; gradients as floats (<2 x float>, the x86-64 return of a struct of two
; floats). Those bytes do not hold two doubles, so Enzyme refuses the pass
; instead of reading doubles out of them.

@__enzyme_register_gradient_rb = global [3 x ptr] [ptr @rb, ptr @rb_aug, ptr @rb_grad]

define double @rb(double %x, double %y) #0 {
  %m = fmul double %x, %y
  ret double %m
}

define internal double @rb_aug(double %x, double %y) {
  %m = fmul double %x, %y
  ret double %m
}

define internal <2 x float> @rb_grad(double %x, double %y, double %d) {
  %gx = fmul double %d, %y
  %gy = fmul double %d, %x
  %fx = fptrunc double %gx to float
  %fy = fptrunc double %gy to float
  %a = insertelement <2 x float> undef, float %fx, i64 0
  %b = insertelement <2 x float> %a, float %fy, i64 1
  ret <2 x float> %b
}

define double @caller(double %x) {
  %r = call double @rb(double %x, double %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test(double %x) {
  %r = call double (...) @__enzyme_autodiff(ptr @caller, double %x)
  ret double %r
}

attributes #0 = { noinline }

; CHECK: Bad return type of custom reverse pass for function rb of type double (double, double)
; CHECK-NEXT:   expected the gradients { double, double } (one per active argument, in order), or a value holding them as the C ABI returns such a struct by value
; CHECK-NEXT:   Instead found rb_grad returning <2 x float>
