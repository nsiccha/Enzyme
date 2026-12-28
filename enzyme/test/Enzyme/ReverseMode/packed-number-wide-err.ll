; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; struct { double u; int flag; int n; double v; } in one integer, whose flag is
; set. Nothing is known of the result, as it is wider than 128 bits, and a store
; of it would lose the derivatives of u and v without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @__enzyme_autodiff(...)

@enzyme_dup = external global i32

define internal void @f(ptr %x, ptr %out) {
entry:
  %u = load double, ptr %x, align 8
  %ue = fadd double %u, 1.0
  %fp = getelementptr i8, ptr %x, i64 8
  %flag = load i32, ptr %fp, align 8
  %fe = sitofp i32 %flag to double
  %np = getelementptr i8, ptr %x, i64 12
  %n = load i32, ptr %np, align 4
  %ne = sitofp i32 %n to double
  %vp = getelementptr i8, ptr %x, i64 16
  %v = load double, ptr %vp, align 8
  %ve = fadd double %v, 1.0
  %h = load i192, ptr %x, align 8
  %k = or i192 %h, 18446744073709551616
  store i192 %k, ptr %out, align 8
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %d = load i32, ptr @enzyme_dup, align 4
  call void (...) @__enzyme_autodiff(ptr @f, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %out, ptr %dout)
  ret void
}

; CHECK: cannot handle unknown binary operator:   %k = or i192 %h, 18446744073709551616
