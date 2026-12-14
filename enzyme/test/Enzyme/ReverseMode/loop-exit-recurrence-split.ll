; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Whether every entry of a row is as expected is a recurrence of the inner
; loop, so the reverse pass cannot recompute it. It is only read after that
; loop, which is all the reverse pass needs to repeat the branch there, so the
; augmented pass stores one flag per row, at the inner loop's exit, and the
; loop itself stores nothing.

define void @rows(ptr noalias %x, ptr noalias %idx, i64 %m, i64 %n, ptr noalias %out) {
entry:
  br label %outer

outer:
  %j = phi i64 [ 0, %entry ], [ %j.next, %next ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc.next, %next ]
  %base = mul nuw nsw i64 %j, %m
  br label %inner

inner:
  %i = phi i64 [ 0, %outer ], [ %i.next, %inner ]
  %good = phi i1 [ true, %outer ], [ %good.next, %inner ]
  %k = add nuw nsw i64 %base, %i
  %ip = getelementptr inbounds i64, ptr %idx, i64 %k
  %iv = load i64, ptr %ip, align 8, !tbaa !4
  %same = icmp eq i64 %iv, %k
  %good.next = and i1 %good, %same
  %i.next = add nuw nsw i64 %i, 1
  %idone = icmp eq i64 %i.next, %m
  br i1 %idone, label %check, label %inner

check:
  br i1 %good.next, label %use, label %next

use:
  %xp = getelementptr inbounds double, ptr %x, i64 %j
  %xv = load double, ptr %xp, align 8, !tbaa !0
  %sum = fadd double %acc, %xv
  br label %next

next:
  %acc.next = phi double [ %sum, %use ], [ %acc, %check ]
  %j.next = add nuw nsw i64 %j, 1
  %jdone = icmp eq i64 %j.next, %n
  br i1 %jdone, label %exit, label %outer

exit:
  store double %acc.next, ptr %out, align 8, !tbaa !0
  ret void
}

define ptr @aug(ptr %x, ptr %dx, ptr %idx, i64 %m, i64 %n, ptr %out, ptr %dout) {
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @rows, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %idx, i64 %m, i64 %n, ptr %out, ptr %dout)
  ret ptr %t
}

define void @rev(ptr %x, ptr %dx, ptr %idx, i64 %m, i64 %n, ptr %out, ptr %dout, ptr %tape) {
  call void (...) @__enzyme_reverse(ptr @rows, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %idx, i64 %m, i64 %n, ptr %out, ptr %dout, ptr %tape)
  ret void
}

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

!0 = !{!1, !1, i64 0}
!1 = !{!"double", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"long", !2, i64 0}

; CHECK: define internal ptr @augmented_rows(
; CHECK:      inner:
; CHECK-NOT:    store
; CHECK-NOT:    @realloc
; CHECK:        br i1 %idone, label %check, label %inner

; CHECK:      check:
; CHECK-NEXT:   %[[slot:.+]] = getelementptr inbounds {{(nuw )?}}i1, ptr %{{.+}}, i64 %iv1
; CHECK-NEXT:   store i1 %good.next, ptr %[[slot]], align 1
; CHECK-NEXT:   br i1 %good.next, label %use, label %next

; CHECK:      use:
; CHECK-NOT:    store
; CHECK:      exit:

; CHECK: define internal void @differows(
; CHECK:      inner:
; CHECK-NOT:    load
; CHECK:        br i1 %idone, label %check, label %inner

; CHECK:      invertnext:
; CHECK:        %[[rslot:.+]] = getelementptr inbounds {{(nuw )?}}i1, ptr %{{.+}}, i64 %"iv1'ac.0"
; CHECK-NEXT:   %[[flag:.+]] = load i1, ptr %[[rslot]], align 1
; CHECK:        br i1 %[[flag]], label %invertuse
