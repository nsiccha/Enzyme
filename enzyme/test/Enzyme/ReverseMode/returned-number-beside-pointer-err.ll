; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The derivative of @step cannot return the shadow of the pointer and take the
; adjoint of the number.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal { double, ptr } @step(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  ret { double, ptr } %b
}

define double @f(ptr %x) {
entry:
  %h = call { double, ptr } @step(ptr %x)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: No derivative available for the number in the result of a call whose pointer is used, too
