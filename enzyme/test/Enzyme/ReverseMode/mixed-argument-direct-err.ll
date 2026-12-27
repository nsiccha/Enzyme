; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; An argument holds the bits of a number in a vector of integers. It is not
; passed in pieces that have a derivative of their own, so the derivative of the
; number would be lost without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal double @take({ double, <2 x i64>, i64 } %s) {
entry:
  %u = extractvalue { double, <2 x i64>, i64 } %s, 1
  %b = extractelement <2 x i64> %u, i32 1
  %q = bitcast i64 %b to double
  %r = fmul double %q, 7.000000e+00
  ret double %r
}

define double @f(double %x) {
entry:
  %m = fmul double %x, 3.000000e+00
  %b = bitcast double %m to i64
  %v = insertelement <2 x i64> zeroinitializer, i64 %b, i32 1
  %s0 = insertvalue { double, <2 x i64>, i64 } undef, double %x, 0
  %s1 = insertvalue { double, <2 x i64>, i64 } %s0, <2 x i64> %v, 1
  %s2 = insertvalue { double, <2 x i64>, i64 } %s1, i64 1, 2
  %r = call double @take({ double, <2 x i64>, i64 } %s2)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test_f(double %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, double %x)
  ret double %r
}

; CHECK: No derivative available for the number in an argument of a call, which holds more than the number
