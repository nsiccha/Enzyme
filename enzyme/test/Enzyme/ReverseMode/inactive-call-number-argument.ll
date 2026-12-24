; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; Functions that return a pointer and store nothing, called where only the
; shadow of the result is used. The load in @pick is active, because its number
; is handed to @choose, and the rule of @norm writes to the shadow it is given.
; The load in @second is active, because it holds a number beside the pointer.
; @_ZNSt4pickEPd has a name for which there may be a rule, but also a body.
; @marked loads only pointers, but calls a function that is marked as active.
; Their reverse uses the shadow of %x, so it must not be undefined. @find loads
; no number, and its reverse uses no shadow.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal ptr @choose(ptr %x, double %v) noinline {
  %c = fcmp ogt double %v, 1.000000e+00
  %a = getelementptr double, ptr %x, i64 1
  %b = getelementptr double, ptr %x, i64 2
  %s = select i1 %c, ptr %a, ptr %b
  ret ptr %s
}

define internal ptr @pick(ptr %x) noinline readonly {
  %v = load double, ptr %x, align 8
  %s = call ptr @choose(ptr %x, double %v)
  ret ptr %s
}

define internal double @norm(ptr %x) noinline readonly !enzyme_augment !0 !enzyme_gradient !1 {
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  ret double %m
}

define internal { ptr, double } @norm_augment(ptr %x, ptr %dx) noinline {
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { ptr, double } undef, ptr null, 0
  %b = insertvalue { ptr, double } %a, double %m, 1
  ret { ptr, double } %b
}

define internal void @norm_gradient(ptr %x, ptr %dx, double %dr, ptr %tape) noinline {
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %dr
  %d = load double, ptr %dx, align 8
  %n = fadd double %d, %m
  store double %n, ptr %dx, align 8
  ret void
}

define internal ptr @ruled(ptr %x) noinline readonly {
  %v = call double @norm(ptr %x)
  %c = fcmp ogt double %v, 1.000000e+00
  %a = getelementptr double, ptr %x, i64 1
  %s = select i1 %c, ptr %a, ptr %x
  ret ptr %s
}

define internal ptr @second(ptr %x) noinline readonly {
  %v = load { double, ptr }, ptr %x, align 8
  %s = extractvalue { double, ptr } %v, 1
  ret ptr %s
}

define internal ptr @_ZNSt4pickEPd(ptr %x) noinline {
  %r = call ptr @malloc(i64 8)
  %v = load double, ptr %x, align 8
  store double %v, ptr %r, align 8
  ret ptr %r
}

define internal ptr @find(ptr %x) noinline readonly {
  %a = getelementptr inbounds { double, ptr }, ptr %x, i64 0, i32 1
  %s = load ptr, ptr %a, align 8
  ret ptr %s
}

define internal ptr @next(ptr %x) noinline readonly "enzyme_active" {
  %a = getelementptr inbounds { double, ptr }, ptr %x, i64 0, i32 1
  %s = load ptr, ptr %a, align 8
  ret ptr %s
}

define internal ptr @marked(ptr %x) noinline readonly {
  %a = getelementptr inbounds { double, ptr }, ptr %x, i64 0, i32 1
  %q = load ptr, ptr %a, align 8
  %s = call ptr @next(ptr %q)
  ret ptr %s
}

define double @use_pick(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @pick(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @use_ruled(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @ruled(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @use_second(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @second(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @use_std(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @_ZNSt4pickEPd(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @use_marked(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @marked(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

define double @use_find(ptr %x) {
entry:
  %w = call ptr @malloc(i64 8)
  %e = call ptr @malloc(i64 16)
  store ptr %e, ptr %w, align 8
  %y = load double, ptr %x, align 8
  %p = call ptr @find(ptr %x)
  %d = load ptr, ptr %w, align 8
  store ptr %p, ptr %d, align 8
  %r = fmul double %y, %y
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx) {
entry:
  %pick = call double (...) @__enzyme_autodiff(ptr @use_pick, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %ruled = call double (...) @__enzyme_autodiff(ptr @use_ruled, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %second = call double (...) @__enzyme_autodiff(ptr @use_second, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %std = call double (...) @__enzyme_autodiff(ptr @use_std, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %marked = call double (...) @__enzyme_autodiff(ptr @use_marked, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %find = call double (...) @__enzyme_autodiff(ptr @use_find, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

!0 = !{ptr @norm_augment}
!1 = !{ptr @norm_gradient}

; CHECK: define internal void @diffeuse_pick(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @diffepick(ptr {{.*}}%x, ptr {{.*}}%"x'"
; CHECK: define internal void @diffeuse_ruled(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @differuled(ptr {{.*}}%x, ptr {{.*}}%"x'"
; CHECK: define internal void @diffeuse_second(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @diffesecond(ptr {{.*}}%x, ptr {{.*}}%"x'"
; CHECK: define internal void @diffeuse_std(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @diffe_ZNSt4pickEPd(ptr {{.*}}%x, ptr {{.*}}%"x'"
; CHECK: define internal void @diffeuse_marked(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @diffemarked(ptr {{.*}}%x, ptr {{.*}}%"x'"
; CHECK: define internal void @diffeuse_find(ptr {{.*}}%x, ptr {{.*}}%"x'", double %differeturn)
; CHECK: call {{.*}}void @diffefind(ptr {{.*}}%x, ptr undef
