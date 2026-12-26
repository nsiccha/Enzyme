; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S 2>&1 | FileCheck %s; fi

; The augmented forward pass has a parameter too many. It is not called for
; several shadows then, which is an error and no crash.

@__enzyme_register_gradient_sq = global [3 x ptr] [ptr @sq, ptr @sq_aug, ptr @sq_rev]

declare void @__enzyme_autodiff(...)

define internal void @sq(ptr %x, ptr %y) noinline {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %y
  ret void
}

define internal ptr @sq_aug(ptr noalias %x, ptr noalias %dx, ptr noalias %y, ptr noalias %dy, i64 %more) {
entry:
  %v = load double, ptr %x
  %r = fmul double %v, %v
  store double %r, ptr %y
  ret ptr null
}

define internal void @sq_rev(ptr noalias %x, ptr noalias %dx, ptr noalias %y, ptr noalias %dy, ptr %tape) {
entry:
  %g = load double, ptr %dy
  store double 0.000000e+00, ptr %dy
  %v = load double, ptr %x
  %v2 = fmul double %v, 2.000000e+00
  %add = fmul double %g, %v2
  %old = load double, ptr %dx
  %new = fadd double %old, %add
  store double %new, ptr %dx
  ret void
}

define internal void @f(ptr noalias %x, ptr noalias %y) {
entry:
  call void @sq(ptr %x, ptr %y)
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %dx2, ptr %y, ptr %dy, ptr %dy2) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %dy2)
  ret void
}

; CHECK: Enzyme: Cannot use the custom rule of sq for several shadows at once (enzyme_width): its augmented forward pass has the wrong number of parameters
