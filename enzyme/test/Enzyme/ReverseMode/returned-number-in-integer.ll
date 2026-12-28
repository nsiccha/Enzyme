; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; C returns struct { float v; int n; } as one integer. The derivative of v was
; lost without a message. A count in the other half is no number.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal i64 @pack(ptr %x) {
entry:
  %v = load float, ptr %x, align 4
  %m = fmul float %v, %v
  %i = getelementptr float, ptr %x, i64 2
  %w = load float, ptr %i, align 4
  %c = fcmp ogt float %w, 0.000000e+00
  %n0 = zext i1 %c to i64
  %n = shl i64 %n0, 32
  %b = bitcast float %m to i32
  %z = zext i32 %b to i64
  %o = or i64 %n, %z
  ret i64 %o
}

define double @number(ptr %x) {
entry:
  %h = call i64 @pack(ptr %x)
  %t = trunc i64 %h to i32
  %f = bitcast i32 %t to float
  %r = fpext float %f to double
  ret double %r
}

define double @count(ptr %x) {
entry:
  %h = call i64 @pack(ptr %x)
  %n = lshr i64 %h, 32
  %c = uitofp i64 %n to double
  %p = getelementptr float, ptr %x, i64 1
  %f = load float, ptr %p, align 4
  %e = fpext float %f to double
  %r = fmul double %e, %c
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test_number(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @number, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_count(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @count, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: define internal void @diffenumber(
; CHECK: call void @diffepack(ptr %x, ptr %"x'", i64 %{{.*}})

; CHECK: define internal void @diffepack({{.*}}, i64 %differeturn)
; CHECK: and i64 %{{.*}}, 4294967295

; CHECK: define internal void @diffecount(
; CHECK-NOT: @diffepack(ptr %x, ptr %"x'", i64
; CHECK: ret void
