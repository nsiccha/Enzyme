; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; The inner loop steps through x four elements at a time up to n & ~3, as a
; loop unrolled or vectorized by four does, and runs only when n >= 4. Its
; cache is allocated before the outer loop, where its trip count
; ((n & ~3) - 4) /u 4 + 1 is 2^62 for n < 4: as a byte size it overflows.
; Where the inner loop's guard fails, the limit must be zero.

declare void @__enzyme_autodiff(...)

define double @f(ptr nocapture readonly %x, i64 %outer_n, i64 %n) {
entry:
  %n.vec = and i64 %n, -4
  %small = icmp ult i64 %n, 4
  br label %outer

outer:
  %i = phi i64 [ 0, %entry ], [ %i.next, %outer.latch ]
  %acc = phi double [ 1.000000e+00, %entry ], [ %acc.next, %outer.latch ]
  br i1 %small, label %outer.latch, label %inner

inner:
  %j = phi i64 [ 0, %outer ], [ %j.next, %inner ]
  %p = phi double [ %acc, %outer ], [ %p.next, %inner ]
  %xj = getelementptr inbounds double, ptr %x, i64 %j
  %v = load double, ptr %xj, align 8
  %p.next = fmul double %p, %v
  %j.next = add nuw i64 %j, 4
  %done = icmp eq i64 %j.next, %n.vec
  br i1 %done, label %outer.latch, label %inner

outer.latch:
  %acc.next = phi double [ %acc, %outer ], [ %p.next, %inner ]
  %i.next = add nuw nsw i64 %i, 1
  %outer.done = icmp eq i64 %i.next, %outer_n
  br i1 %outer.done, label %exit, label %outer

exit:
  ret double %acc.next
}

define void @df(ptr %x, ptr %dx, i64 %outer_n, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %outer_n, i64 %n)
  ret void
}

; CHECK-LABEL: define internal void @diffef(
; CHECK: %[[FROZEN:.+]] = freeze i1 %small
; CHECK-NEXT: %[[RUNS:.+]] = xor i1 %[[FROZEN]], true
; CHECK-NEXT: %[[GUARDED:.+]] = select i1 %[[RUNS]], i64 %{{.+}}, i64 -1
; CHECK-NEXT: %[[ADD:.+]] = add nsw i64 %[[GUARDED]], 1
; CHECK-NEXT: %[[NEG:.+]] = icmp slt i64 %[[ADD]], 0
; CHECK-NEXT: %[[LIM:.+]] = select i1 %[[NEG]], i64 0, i64 %[[ADD]]
