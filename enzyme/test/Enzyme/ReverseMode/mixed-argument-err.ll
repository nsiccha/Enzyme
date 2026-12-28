; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The reverse of a function that is called through a pointer returns no adjoint
; of a number that shares its argument with a pointer. The derivative of the
; number would be lost without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal double @part({ double, ptr } %c) {
entry:
  %r = extractvalue { double, ptr } %c, 0
  ret double %r
}

define internal double @call(ptr %g, ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double %g({ double, ptr } %b)
  ret double %r
}

define double @f(ptr %x) {
entry:
  %r = call double @call(ptr @part, ptr %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test_f(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: No derivative available for the number in an argument of a call through a pointer
