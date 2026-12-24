; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Reduced from Enzyme.jl on Julia 1.10:
;   f(a, x) = (w = [a, x * x']; g(w[1], x))
; with a constant matrix a. The product is stored in the vector w and never read
; again, so the call that makes it is an inactive instruction. The shadow of w
; still holds the shadow of the product, so the call has an augmented primal and
; a reverse. The reverse adds (zeros) into the shadow of x. It got an undefined
; pointer for that shadow, and wrote to it.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal ptr @scaled(ptr %x)  {
entry:
  %r = call ptr @malloc(i64 8)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %r, align 8
  ret ptr %r
}

define internal double @total(ptr %a, ptr %x) {
entry:
  %v = load double, ptr %a, align 8
  %y = load double, ptr %x, align 8
  %m = fmul double %v, %y
  ret double %m
}

define double @f(ptr %a, ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %p = call ptr @scaled(ptr %x)
  %d = load ptr, ptr %w, align 8
  %d1 = getelementptr inbounds ptr, ptr %d, i64 1
  store ptr %p, ptr %d1, align 8
  
  %r = call double @total(ptr %a, ptr %x)
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %a, ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_const", ptr %a, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; The reverse call gets the shadow of x, not an undefined value.
; CHECK: define internal void @diffef(
; CHECK: call { { ptr, ptr }, ptr, ptr } @augmented_scaled(ptr %x, ptr %"x'")
; CHECK-NOT: undef
; CHECK: call void @diffescaled(ptr %x, ptr %"x'", { ptr, ptr } %{{.*}})
; CHECK: ret void

; CHECK: define internal void @diffescaled(ptr {{.*}}%x, ptr {{.*}}%"x'", { ptr, ptr } %tapeArg)
; CHECK: store double %{{.*}}, ptr %"x'"
