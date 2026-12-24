; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; struct { int flag; float v; } in an integer, stored without being read again.
; Changing the flag does not make all of it an integer, which would lose the
; derivative of v without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @__enzyme_autodiff(...)

@enzyme_dup = external global i32

define internal void @f(ptr %x, ptr %out) {
entry:
  %x0 = load double, ptr %x, align 8
  %v = fptrunc double %x0 to float
  %b = bitcast float %v to i32
  %z = zext i32 %b to i64
  %s = shl nuw i64 %z, 32
  %h = or i64 %s, 6
  %k = xor i64 %h, 1
  store i64 %k, ptr %out, align 4
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %d = load i32, ptr @enzyme_dup, align 4
  call void (...) @__enzyme_autodiff(ptr @f, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %out, ptr %dout)
  ret void
}

; CHECK: cannot handle unknown binary operator:   %k = xor i64 %h, 1
