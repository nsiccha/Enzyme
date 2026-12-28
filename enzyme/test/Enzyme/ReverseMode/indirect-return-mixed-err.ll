; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; The reverse of @step takes no adjoint, as its integer could be a pointer.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define double @f(ptr %step, ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %h = call { double, i64 } %step(double %v)
  %r = extractvalue { double, i64 } %h, 0
  %n = extractvalue { double, i64 } %h, 1
  %s = sitofp i64 %n to double
  %t = fmul double %r, %s
  ret double %t
}

declare double @__enzyme_autodiff(...)

define double @test(ptr %step, ptr %dstep, ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: No derivative available for the result of an indirect call, which holds more than floating-point numbers
