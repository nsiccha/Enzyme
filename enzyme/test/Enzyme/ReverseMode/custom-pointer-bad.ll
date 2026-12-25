; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o /dev/null 2>&1 | FileCheck %s; fi

; A function with a rule that is called through a pointer. The augmented pass returns only a
; number, which is the value of the function, but the reverse pass also takes a tape. The error has to
; name the function and the reverse pass, as it does for a direct call.

; CHECK: Bad function type of custom reverse pass for function sq of type double (double)

@pick = global ptr @sq, align 8

define internal double @augment_sq(double %x) {
  %m = fmul double %x, %x
  ret double %m
}

define internal double @gradient_sq(double %x, double %dr, double %tape) {
  %d = fmul double %tape, %dr
  ret double %d
}

define internal double @sq(double %x) noinline !enzyme_augment !0 !enzyme_gradient !1 {
  %m = fmul double %x, %x
  ret double %m
}

define double @f(double %x) {
  %fn = load volatile ptr, ptr @pick, align 8
  %r = call double %fn(double %x)
  ret double %r
}

define double @df(double %x) {
  %d = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %d
}

declare double @__enzyme_autodiff(...)

!0 = !{ptr @augment_sq}
!1 = !{ptr @gradient_sq}
