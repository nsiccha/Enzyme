; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=hoisted -S -o /dev/null | FileCheck %s --check-prefix=HOISTED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=swapped -S -o /dev/null | FileCheck %s --check-prefix=SWAPPED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=recurrence -S -o /dev/null | FileCheck %s --check-prefix=RECURRENCE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=stored -S -o /dev/null | FileCheck %s --check-prefix=STORED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=rebase -S -o /dev/null | FileCheck %s --check-prefix=REBASE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=integers -S -o /dev/null | FileCheck %s --check-prefix=INTEGERS; fi

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

; The overlap check `dst - src + offset < 32` of a vectorized copy, after its
; part `offset - src` was hoisted out of a loop. %reversed holds an address with
; its sign reversed. It is no pointer, and not an integer either: adding the
; address %to to it gives an integer.
define i1 @hoisted(ptr %src, ptr %dst, i64 %offset) {
entry:
  %from = ptrtoint ptr %src to i64
  %reversed = sub i64 %offset, %from
  %more = add i64 %reversed, 16
  %to = ptrtoint ptr %dst to i64
  %distance = add i64 %more, %to
  %close = icmp ult i64 %distance, 32
  ret i1 %close
}

; HOISTED: %from = ptrtoint ptr %src to i64: {[-1]:Pointer}
; HOISTED: %reversed = sub i64 %offset, %from: {}
; HOISTED: %more = add i64 %reversed, 16: {}
; HOISTED: %to = ptrtoint ptr %dst to i64: {[-1]:Pointer}
; HOISTED: %distance = add i64 %more, %to: {[-1]:Integer}

; The address first, and the reversed one as `~src`.
define i1 @swapped(ptr %src, ptr %dst) {
entry:
  %from = ptrtoint ptr %src to i64
  %reversed = xor i64 %from, -1
  %to = ptrtoint ptr %dst to i64
  %distance = add i64 %to, %reversed
  %close = icmp ult i64 %distance, 32
  ret i1 %close
}

; SWAPPED: %reversed = xor i64 %from, -1: {}
; SWAPPED: %to = ptrtoint ptr %dst to i64: {[-1]:Pointer}
; SWAPPED: %distance = add i64 %to, %reversed: {[-1]:Integer}

; The reversed address moves with an outer loop.
define void @recurrence(ptr %src, ptr %dst, i64 %n) {
entry:
  %from = ptrtoint ptr %src to i64
  %to = ptrtoint ptr %dst to i64
  %start = sub i64 0, %from
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %reversed = phi i64 [ %start, %entry ], [ %reversed.next, %loop ]
  %distance = add i64 %to, %reversed
  %close = icmp ult i64 %distance, 32
  %flag = getelementptr inbounds i8, ptr %dst, i64 %i
  store i1 %close, ptr %flag
  %i.next = add nuw nsw i64 %i, 1
  %reversed.next = add i64 %reversed, -8
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

; RECURRENCE: %reversed = phi i64 [ %start, %entry ], [ %reversed.next, %loop ]: {}
; RECURRENCE: %distance = add i64 %to, %reversed: {[-1]:Integer}

; The end of a block, and an offset from its begin, stored as integers.
define void @stored(ptr %src, ptr %out, i64 %offset) {
entry:
  %from = ptrtoint ptr %src to i64
  %end = add i64 %from, 32
  store i64 %end, ptr %out, !tbaa !0
  %second = getelementptr inbounds i64, ptr %out, i64 1
  %reversed = sub i64 %offset, %from
  store i64 %reversed, ptr %second, !tbaa !0
  ret void
}

; STORED: ptr %src: {[-1]:Pointer}
; STORED: i64 %offset: {[-1]:Integer}
; STORED: %end = add i64 %from, 32: {[-1]:Integer}
; STORED: %reversed = sub i64 %offset, %from: {[-1]:Integer}

; A pointer moved to another block stays a pointer, also where only an integer
; load says what the old address is.
define double @rebase(ptr %slot, ptr %oldblock, ptr %newblock) {
entry:
  %old = load i64, ptr %slot, !tbaa !0
  %oldbase = ptrtoint ptr %oldblock to i64
  %offset = sub i64 %old, %oldbase
  %newbase = ptrtoint ptr %newblock to i64
  %new = add i64 %offset, %newbase
  %p = inttoptr i64 %new to ptr
  %value = load double, ptr %p
  ret double %value
}

; REBASE: %new = add i64 %offset, %newbase: {[-1]:Pointer, [-1,0]:Float@double}

; Without an address, an integer sum still makes both of its terms integers.
define i1 @integers(ptr %p) {
entry:
  %a = load i64, ptr %p
  %second = getelementptr inbounds i64, ptr %p, i64 1
  %b = load i64, ptr %second
  %sum = add i64 %a, %b
  %close = icmp ult i64 %sum, 32
  ret i1 %close
}

; INTEGERS: %a = load i64, ptr %p{{.*}}: {[-1]:Integer}
; INTEGERS: %b = load i64, ptr %second{{.*}}: {[-1]:Integer}
; INTEGERS: %sum = add i64 %a, %b: {[-1]:Integer}

!0 = !{!1, !1, i64 0}
!1 = !{!"long", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
