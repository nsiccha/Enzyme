; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fill -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=far -S -o /dev/null | FileCheck %s --check-prefix=FAR; fi
;
; One allocation holds a 16-byte header { ptr data, ptr next } and then the
; doubles. A loop from i = 1 reads the previous element, out[i - 2], only when
; i > 1; with out = block + 16, clang folds that read to `block + 8 * i`.
; knownIntegralValues gives the index only its start value, 1, which would type
; the read at block + 8, the header's `next` pointer, and conflict with the
; double it loads. The guard rules i = 1 out, so the read is typed from i = 2,
; the first element. In @far the guard rules out every index up to
; -enzyme-max-int-offset, so the read's offset stays unknown.

declare noalias ptr @malloc(i64)

define void @fill(i64 %n, i1 %c) {
entry:
  %bytes = shl i64 %n, 3
  %size = add i64 %bytes, 16
  %block = call noalias ptr @malloc(i64 %size)
  %data = getelementptr i8, ptr %block, i64 16
  store ptr %data, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  store double 0.000000e+00, ptr %data, align 8, !tbaa !4
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %gt = icmp ugt i64 %i, 1
  %guard = select i1 %c, i1 %gt, i1 false
  br i1 %guard, label %prev, label %latch

prev:
  %src = getelementptr double, ptr %block, i64 %i
  %v = load double, ptr %src, align 8, !tbaa !4
  %dst = getelementptr double, ptr %next, i64 %i
  store double %v, ptr %dst, align 8, !tbaa !4
  br label %latch

latch:
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @far(i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %size = add i64 %bytes, 16
  %block = call noalias ptr @malloc(i64 %size)
  %data = getelementptr i8, ptr %block, i64 16
  store ptr %data, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %gt = icmp ugt i64 %i, 1000
  br i1 %gt, label %prev, label %latch

prev:
  %src = getelementptr double, ptr %block, i64 %i
  %v = load double, ptr %src, align 8, !tbaa !4
  br label %latch

latch:
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

!0 = !{!1, !1, i64 0}
!1 = !{!"any pointer", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"double", !2, i64 0}

; CHECK: fill - {} |{[-1]:Integer}:{} {[-1]:Integer}:{}
; CHECK: %block = call noalias ptr @malloc(i64 %size): {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double, [-1,0,8]:Float@double, [-1,8]:Pointer, [-1,16]:Float@double, [-1,24]:Float@double}
; CHECK: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double}
; CHECK-NEXT: %v = load double, ptr %src, align 8, !tbaa !{{[0-9]+}}: {[-1]:Float@double}
; CHECK-NEXT: %dst = getelementptr double, ptr %next, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}

; FAR: far - {} |{[-1]:Integer}:{}
; FAR: %block = call noalias ptr @malloc(i64 %size): {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer}
; FAR: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}
