; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The product is returned through memory of the caller and never read again, so
; the call is an inactive instruction that returns nothing. Its reverse is only
; called to free the product, but it adds (zeros) into the shadow of x, as in
; inactive-call-argument-shadow.ll.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal void @scaled(ptr noalias nocapture sret({ptr, i64}) %out, ptr nocapture readonly %x) {
entry:
  %r = call ptr @malloc(i64 8)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %r, align 8
  store ptr %r, ptr %out, align 8
  ret void
}

define double @f(ptr %a, ptr %x) {
entry:
  %s = alloca {ptr, i64}
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  call void @scaled(ptr sret({ptr, i64}) %s, ptr %x)
  %p = load ptr, ptr %s, align 8
  %d = load ptr, ptr %w, align 8
  %d1 = getelementptr inbounds ptr, ptr %d, i64 1
  store ptr %p, ptr %d1, align 8
  %v = load double, ptr %a, align 8
  %y = load double, ptr %x, align 8
  %r = fmul double %v, %y
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %a, ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %a, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK: call void @diffescaled(ptr {{.*}}, ptr %x, ptr %"x'", ptr %{{.*}})
; CHECK: ret void
