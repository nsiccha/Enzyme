; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The inner loop's cache is allocated before the outer loop, and the only
; branch between the outer header and the inner loop is a bounds check whose
; failing edge ends in unreachable. The augmented pass sizes the cache with
; that condition (zero rows where it fails). The reverse function of the split
; derivative does not keep the condition, as no reverse control flow depends
; on it, so it must not read it: it reads the cache from the tape and indexes
; it only where the inner loop ran, where the condition held.

declare void @abort() noreturn nounwind

define void @f(ptr noalias %x, ptr noalias %out, i64 %outer_n, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  br i1 %empty, label %oob, label %inner

oob:
  call void @abort()
  unreachable

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %p = phi double [ 1.000000e+00, %outer ], [ %p.next, %inner ]
  %xj = getelementptr inbounds double, ptr %x, i64 %j
  %v = load double, ptr %xj, align 8
  %p.next = fmul double %p, %v
  %j.next = add nuw i64 %j, 1
  %done = icmp eq i64 %j.next, %n
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %o = getelementptr inbounds double, ptr %out, i64 %i
  store double %p.next, ptr %o, align 8
  %i.next = add nuw nsw i64 %i, 1
  %outer.done = icmp eq i64 %i.next, %outer_n
  br i1 %outer.done, label %exit, label %outer

exit:
  ret void
}

define ptr @aug(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n) {
entry:
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @f, ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n)
  ret ptr %t
}

define void @rev(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n, ptr %tape) {
entry:
  call void (...) @__enzyme_reverse(ptr @f, ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n, ptr %tape)
  ret void
}

define void @comb(ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, ptr %out, ptr %dout, i64 %outer_n, i64 %n)
  ret void
}

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare void @__enzyme_autodiff(...)

; CHECK-LABEL: define internal {{.*}} @augmented_f(
; CHECK: %[[FROZEN:.+]] = freeze i1 %empty
; CHECK-NEXT: %[[RUNS:.+]] = xor i1 %[[FROZEN]], true
; CHECK-NEXT: %[[GUARDED:.+]] = select i1 %[[RUNS]], i64 %{{.+}}, i64 -1
; CHECK-NEXT: %[[ADD:.+]] = add nsw i64 %[[GUARDED]], 1

; The reverse function of the split derivative builds no guard.
; CHECK-LABEL: define internal void @diffef(
; CHECK-NOT: freeze
; CHECK: {{^}}}

; The combined derivative guards its allocation; its reverse pass computes the
; unguarded limit.
; CHECK-LABEL: define internal void @diffef.{{[0-9]+}}(
; CHECK: %[[CFROZEN:.+]] = freeze i1 %empty
; CHECK-NEXT: %[[CRUNS:.+]] = xor i1 %[[CFROZEN]], true
; CHECK-NEXT: %[[CGUARDED:.+]] = select i1 %[[CRUNS]], i64 %{{.+}}, i64 -1
; CHECK-NOT: freeze
; CHECK: {{^}}}
