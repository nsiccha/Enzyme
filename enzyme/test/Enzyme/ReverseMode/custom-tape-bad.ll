; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The custom augmented forward pass of @tb returns two doubles as its tape, but
; its custom reverse pass takes three doubles after the shadows. The third would
; come from bytes the tape does not have, so Enzyme refuses the pass instead of
; reading past the tape.

@__enzyme_register_gradient_tb = global [3 x ptr] [ptr @tb, ptr @tb_aug, ptr @tb_grad]

define void @tb(ptr %x, ptr %y) #0 {
  %v = load double, ptr %x
  %m = fmul double %v, %v
  store double %m, ptr %y
  ret void
}

define internal { double, double } @tb_aug(ptr %x, ptr %dx, ptr %y, ptr %dy) {
  %v = load double, ptr %x
  %m = fmul double %v, %v
  store double %m, ptr %y
  %a = insertvalue { double, double } undef, double %v, 0
  %b = insertvalue { double, double } %a, double %m, 1
  ret { double, double } %b
}

define internal void @tb_grad(ptr %x, ptr %dx, ptr %y, ptr %dy, double %t0, double %t1, double %t2) {
  %g = load double, ptr %dy
  %s = fmul double %g, %t0
  %d = load double, ptr %dx
  %d1 = fadd double %d, %s
  store double %d1, ptr %dx
  ret void
}

define void @caller(ptr %x, ptr %y) {
  call void @tb(ptr %x, ptr %y)
  ret void
}

declare void @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy) {
  call void (...) @__enzyme_autodiff(ptr @caller, ptr %x, ptr %dx, ptr %y, ptr %dy)
  ret void
}

attributes #0 = { noinline }

; CHECK: Bad function type of custom reverse pass for function tb
; CHECK-NEXT: expected gradient function to have argument types [ptr, ptr, ptr, ptr, /*tapeType=*/{ double, double }]
