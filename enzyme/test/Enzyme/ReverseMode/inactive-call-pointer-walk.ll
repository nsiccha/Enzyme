; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; A walk through a linked list whose step is a function that is not inlined.
; @next returns a pointer it kept in memory of its own: it is an inactive
; instruction that stores, and its shadow is used by the next iteration, through
; the phi that is also its argument. Asking whether the reverse of @next needs
; the shadow of its argument must not ask the same question again. In @latefirst
; and @earlyfirst the load and the call use the phi in either order.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define internal ptr @next(ptr %n) noinline "enzyme_LocalReadOnlyOrThrow" {
entry:
  %own = alloca ptr, align 8
  %p = getelementptr inbounds { double, ptr }, ptr %n, i64 0, i32 1
  %q = load ptr, ptr %p, align 8
  store ptr %q, ptr %own, align 8
  %r = load ptr, ptr %own, align 8
  ret ptr %r
}

define double @latefirst(ptr %head) {
entry:
  br label %loop

loop:
  %n = phi ptr [ %head, %entry ], [ %nx, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s1, %loop ]
  %v = load double, ptr %n, align 8
  %q = fmul double %v, %v
  %s1 = fadd double %s, %q
  %nx = call ptr @next(ptr %n)
  %c = icmp eq ptr %nx, null
  br i1 %c, label %exit, label %loop

exit:
  ret double %s1
}

define double @earlyfirst(ptr %head) {
entry:
  br label %loop

loop:
  %n = phi ptr [ %head, %entry ], [ %nx, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s1, %loop ]
  %nx = call ptr @next(ptr %n)
  %v = load double, ptr %n, align 8
  %q = fmul double %v, %v
  %s1 = fadd double %s, %q
  %c = icmp eq ptr %nx, null
  br i1 %c, label %exit, label %loop

exit:
  ret double %s1
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %x, ptr %dx) {
entry:
  %a = call double (...) @__enzyme_autodiff(ptr @latefirst, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %b = call double (...) @__enzyme_autodiff(ptr @earlyfirst, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret void
}

; CHECK: define internal void @diffelatefirst(ptr {{.*}}%head, ptr {{.*}}%"head'", double %differeturn)
; CHECK: call { ptr, ptr } @augmented_next(ptr %n, ptr %{{.*}})
; CHECK-NOT: call void @diffenext(ptr %{{.*}}, ptr undef)
; CHECK: define internal void @diffeearlyfirst(ptr {{.*}}%head, ptr {{.*}}%"head'", double %differeturn)
; CHECK: call { ptr, ptr } @augmented_next(ptr %n, ptr %{{.*}})
; CHECK-NOT: call void @diffenext(ptr %{{.*}}, ptr undef)
; CHECK: ret void
