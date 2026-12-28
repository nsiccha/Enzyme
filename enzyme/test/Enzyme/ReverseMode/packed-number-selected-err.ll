; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; { int flag; float v; } in an integer, or another integer of unknown type, is
; passed to a function that stores it. Nothing is known of the selection of the
; two, which would lose the derivative of v without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @__enzyme_autodiff(...)

@enzyme_dup = external global i32
@any = internal constant i64 1

define internal void @put(ptr %out, i64 %v) noinline {
entry:
  store i64 %v, ptr %out, align 4
  ret void
}

define internal void @f(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %u = load i64, ptr @any, align 8
  %c = icmp sgt i32 %n, 1
  %k = select i1 %c, i64 %h, i64 %u
  call void @put(ptr %out, i64 %k)
  ret void
}

define void @df(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %d = load i32, ptr @enzyme_dup, align 4
  call void (...) @__enzyme_autodiff(ptr @f, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %out, ptr %dout)
  ret void
}

; CHECK: {{Cannot deduce type of selection   %k = select i1 %c, i64 %h, i64 %u|Cannot deduce adding type of:   %h = or i64 %vs, %nz}}
