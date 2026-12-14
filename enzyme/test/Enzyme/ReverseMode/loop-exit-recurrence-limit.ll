; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse of %rowend first finds the last iteration of the row it enters.
; That is the row's length minus one, and the length is either the first one or
; what the row before loaded, so finding it branches. The derivative of the sum
; read through the phi at the row's exit is added after that, in the block the
; branches join in.

define double @rows(ptr noalias %x, ptr noalias %lengths, i64 %first) {
entry:
  br label %row

row:
  %i = phi i64 [ 0, %entry ], [ %i.next, %rowend ]
  %n = phi i64 [ %first, %entry ], [ %next, %rowend ]
  %total = phi double [ 0.000000e+00, %entry ], [ %sum.next, %rowend ]
  %i.next = add nuw nsw i64 %i, 1
  br label %cell

cell:
  %j = phi i64 [ 0, %row ], [ %j.next, %cell ]
  %sum = phi double [ %total, %row ], [ %sum.next, %cell ]
  %j.next = add nuw nsw i64 %j, 1
  %p = getelementptr inbounds double, ptr %x, i64 %j
  %v = load double, ptr %p, align 8
  %sq = fmul fast double %v, %v
  store double %sq, ptr %p, align 8
  %sum.next = fadd fast double %sum, %sq
  %done = icmp eq i64 %j.next, %n
  br i1 %done, label %rowend, label %cell

rowend:
  %q = getelementptr inbounds i64, ptr %lengths, i64 %i.next
  %next = load i64, ptr %q, align 8
  %stop = icmp eq i64 %next, 0
  br i1 %stop, label %exit, label %row

exit:
  ret double %sum.next
}

define void @drows(ptr %x, ptr %dx, ptr %lengths, i64 %first) {
entry:
  %size = call i64 (...) @__enzyme_augmentsize(ptr @rows, metadata !"enzyme_dup", metadata !"enzyme_const", metadata !"enzyme_const")
  %tape = alloca i8, i64 %size, align 16
  %r = call double (...) @__enzyme_augmentfwd(ptr @rows, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %tape, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, metadata !"enzyme_const", i64 %first)
  call void (...) @__enzyme_reverse(ptr @rows, metadata !"enzyme_allocated", i64 %size, metadata !"enzyme_tape", ptr %tape, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, metadata !"enzyme_const", i64 %first, double 1.0)
  ret void
}

declare i64 @__enzyme_augmentsize(...)
declare double @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

; CHECK: define internal void @differows(
; CHECK: invertrowend:
; CHECK-NEXT:   %[[iv:.+]] = load i64, ptr %"iv'ac"
; CHECK-NEXT:   %[[later:.+]] = icmp ne i64 %[[iv]], 0
; CHECK-NEXT:   br i1 %[[later]], label %[[loaded:.+]], label %[[initial:.+]]

; CHECK: [[loaded]]:
; CHECK:   %[[next:.+]] = load i64, ptr
; CHECK-NEXT:   br label %[[join:.+]]

; CHECK: [[initial]]:
; CHECK-NEXT:   br label %[[join]]

; CHECK: [[join]]:
; CHECK-NEXT:   %[[n:.+]] = phi i64 [ %[[next]], %[[loaded]] ], [ %first, %[[initial]] ]
; CHECK-NEXT:   %[[last:.+]] = add i64 %[[n]], -1
; CHECK-NEXT:   %[[exit:.+]] = load double, ptr %"sum.next.lcssa'de"
; CHECK-NEXT:   store double 0.000000e+00, ptr %"sum.next.lcssa'de"
; CHECK-NEXT:   %[[old:.+]] = load double, ptr %"sum.next'de"
; CHECK-NEXT:   %[[new:.+]] = fadd {{.*}}double %[[old]], %[[exit]]
; CHECK-NEXT:   store double %[[new]], ptr %"sum.next'de"
; CHECK-NEXT:   br label %[[merge:.+]]

; CHECK: [[merge]]:
; CHECK-NEXT:   store i64 %[[last]], ptr %"iv1'ac"
; CHECK-NEXT:   br label %invertcell
