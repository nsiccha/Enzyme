; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=joined -S -o /dev/null | FileCheck %s --check-prefix=JOINED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=distance -S -o /dev/null | FileCheck %s --check-prefix=DISTANCE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=switched -S -o /dev/null | FileCheck %s --check-prefix=SWITCHED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=merged -S -o /dev/null | FileCheck %s --check-prefix=MERGED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=unguarded -S -o /dev/null | FileCheck %s --check-prefix=UNGUARDED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=case_reads -S -o /dev/null | FileCheck %s --check-prefix=CASE; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=carried -S -o /dev/null | FileCheck %s --check-prefix=CARRIED; fi
;
; One allocation holds a 16-byte header { ptr, ptr } and then doubles. A loop
; from i = 1 reads the previous element, `block + 8 * i`, only past its first
; iteration, so never the header's second pointer at block + 8. Here the guard
; is not on a single path into the read: each path into it tests i for itself
; (@joined; in @distance one of them tests another induction, i - 1), a phi
; merges the tests (@merged), or a switch on i sends the first iterations
; elsewhere (@switched). In @unguarded one path does not test i, in @case_reads
; the case 1 reaches the read, and in @carried the test is the one of the
; iteration before, so i = 1 stays.

declare noalias ptr @malloc(i64)

define void @joined(i64 %n, i1 %c) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  br i1 %c, label %drain, label %direct

direct:
  %first.direct = icmp eq i64 %i, 1
  br i1 %first.direct, label %latch, label %prev

drain:
  %k = phi i64 [ 0, %loop ], [ %k.next, %drain ]
  %k.next = add nuw i64 %k, 1
  %drained = icmp eq i64 %k.next, %n
  br i1 %drained, label %after, label %drain

after:
  %first.after = icmp eq i64 %i, 1
  br i1 %first.after, label %latch, label %check

check:
  %ok = icmp ne i64 %n, 7
  br i1 %ok, label %prev, label %exit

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

define void @distance(i64 %n, i1 %c, i1 %d) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %j = phi i64 [ 0, %entry ], [ %j.next, %latch ]
  br i1 %c, label %left, label %right

left:
  %late = icmp ugt i64 %j, 0
  %both = and i1 %late, %d
  br i1 %both, label %prev, label %latch

right:
  %first = icmp ult i64 %i, 2
  %skip = select i1 %first, i1 true, i1 %d
  br i1 %skip, label %latch, label %prev

prev:
  %src = getelementptr double, ptr %block, i64 %i
  %v = load double, ptr %src, align 8, !tbaa !4
  br label %latch

latch:
  %i.next = add nuw i64 %i, 1
  %j.next = add nuw i64 %j, 1
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @merged(i64 %n, i1 %c, i1 %d) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %late = icmp ugt i64 %i, 1
  br i1 %c, label %left, label %merge

left:
  %other = icmp ne i64 %i, 1
  %both = and i1 %other, %d
  br i1 %d, label %merge, label %right

right:
  br label %merge

merge:
  %go = phi i1 [ %late, %loop ], [ %both, %left ], [ false, %right ]
  br i1 %go, label %prev, label %latch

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

define void @switched(i64 %n) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  switch i64 %i, label %prev [
    i64 1, label %latch
    i64 2, label %latch
  ]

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

define void @unguarded(i64 %n, i1 %c) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  br i1 %c, label %direct, label %other

direct:
  %first = icmp eq i64 %i, 1
  br i1 %first, label %latch, label %read

other:
  %some = icmp eq i64 %n, 7
  br i1 %some, label %latch, label %read

read:
  %src = getelementptr i64, ptr %block, i64 %i
  br label %latch

latch:
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @case_reads(i64 %n) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  switch i64 %i, label %latch [
    i64 1, label %read
    i64 5, label %read
  ]

read:
  %src = getelementptr i64, ptr %block, i64 %i
  br label %latch

latch:
  %i.next = add nuw i64 %i, 1
  %done = icmp eq i64 %i, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define void @carried(i64 %n) {
entry:
  %block = call noalias ptr @malloc(i64 800)
  store ptr null, ptr %block, align 8, !tbaa !0
  %next = getelementptr i8, ptr %block, i64 8
  store ptr null, ptr %next, align 8, !tbaa !0
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %i.next, %latch ]
  %go = phi i1 [ true, %entry ], [ %late, %latch ]
  br i1 %go, label %read, label %latch

read:
  %src = getelementptr i64, ptr %block, i64 %i
  br label %latch

latch:
  %late = icmp ugt i64 %i, 1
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

; JOINED: joined - {} |{[-1]:Integer}:{} {[-1]:Integer}:{}
; JOINED: %block = call noalias ptr @malloc(i64 800): {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer, [-1,16]:Float@double}
; JOINED: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}
; JOINED-NEXT: %v = load double, ptr %src, align 8, !tbaa !{{[0-9]+}}: {[-1]:Float@double}

; DISTANCE: distance - {} |{[-1]:Integer}:{} {[-1]:Integer}:{} {[-1]:Integer}:{}
; DISTANCE: %block = call noalias ptr @malloc(i64 800): {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer, [-1,16]:Float@double}
; DISTANCE: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}

; MERGED: merged - {} |{[-1]:Integer}:{} {[-1]:Integer}:{} {[-1]:Integer}:{}
; MERGED: %block = call noalias ptr @malloc(i64 800): {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer, [-1,16]:Float@double}
; MERGED: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}

; SWITCHED: switched - {} |{[-1]:Integer}:{}
; SWITCHED: %block = call noalias ptr @malloc(i64 800): {[-1]:Pointer, [-1,0]:Pointer, [-1,8]:Pointer, [-1,24]:Float@double}
; SWITCHED: %src = getelementptr double, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Float@double}

; UNGUARDED: unguarded - {} |{[-1]:Integer}:{} {[-1]:Integer}:{}
; UNGUARDED: %src = getelementptr i64, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Pointer}

; CASE: case_reads - {} |{[-1]:Integer}:{}
; CASE: %src = getelementptr i64, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Pointer}

; CARRIED: carried - {} |{[-1]:Integer}:{}
; CARRIED: %src = getelementptr i64, ptr %block, i64 %i: {[-1]:Pointer, [-1,0]:Pointer}
