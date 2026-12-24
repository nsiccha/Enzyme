; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The reverse of a function that is called through a pointer cannot take the
; adjoint of a number in an integer. This stopped on an assertion.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal i64 @pack(ptr %x) {
entry:
  %v = load float, ptr %x, align 4
  %m = fmul float %v, %v
  %i = getelementptr float, ptr %x, i64 2
  %w = load float, ptr %i, align 4
  %c = fcmp ogt float %w, 0.000000e+00
  %n = select i1 %c, i64 4294967296, i64 0
  %b = bitcast float %m to i32
  %z = zext i32 %b to i64
  %o = or i64 %n, %z
  ret i64 %o
}

define internal double @call(ptr %g, ptr %x) {
entry:
  %h = call i64 %g(ptr %x)
  %t = trunc i64 %h to i32
  %f = bitcast i32 %t to float
  %r = fpext float %f to double
  ret double %r
}

define double @f(ptr %x) {
entry:
  %r = call double @call(ptr @pack, ptr %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test_f(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: No derivative available for the result of an indirect call, which holds more than floating-point numbers
