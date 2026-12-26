; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,verify" -S | FileCheck %s; fi

; A rule written in LLVM IR for several shadows takes those of an argument as
; one array. Enzyme calls it once, as it is.

@__enzyme_register_gradient_square = global [3 x ptr] [ptr @square, ptr @square_aug, ptr @square_rev]
@__enzyme_register_gradient_prod = global [3 x ptr] [ptr @prod, ptr @prod_aug, ptr @prod_rev]

; x = x^2 in place, which is right for one call.
define internal void @square(ptr %x) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %x
  ret void
}

define internal double @square_aug(ptr %x, [2 x ptr] %dx) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %x
  ret double %v
}

declare void @square_rev(ptr, [2 x ptr], double)

define internal double @prod(double %a, double %b) {
entry:
  %y = fmul double %a, %b
  ret double %y
}

define internal double @prod_aug(double %a, double %b) {
entry:
  %y = fmul double %a, %b
  ret double %y
}

declare { [2 x double], [2 x double] } @prod_rev(double, double, [2 x double])

define void @f(ptr %x) {
entry:
  call void @square(ptr %x)
  ret void
}

define double @g(double %a, double %b) {
entry:
  %y = call double @prod(double %a, double %b)
  ret double %y
}

define void @caller(ptr %x, ptr %dx, ptr %dx2, double %a, double %b) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2)
  ret void
}

declare void @__enzyme_autodiff(...)

; CHECK-NOT: batch
; CHECK: define internal void @fixgradient_square(ptr %arg0, [2 x ptr] %arg1)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[t:.+]] = call double @square_aug(ptr %arg0, [2 x ptr] %arg1)
; CHECK-NEXT:   call void @square_rev(ptr %arg0, [2 x ptr] %arg1, double %[[t]])
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
