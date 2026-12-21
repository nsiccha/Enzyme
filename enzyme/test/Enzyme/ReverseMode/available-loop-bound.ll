; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -enzyme-register-reduce=true -S | FileCheck %s --check-prefix=REDUCE

; A previous width feeds both the next branch and one input to its merge.
; Reconstructing the limit used to build the first diamond twice in the
; reverse loop, only to use the original limit anyway. Check before DCE.
; Register reduction can still request recomputation.
; CHECK-LABEL: define internal void @diffeproduct(
; CHECK: %limit = phi i64
; CHECK: invertloop:
; CHECK-NOT: icmp eq i64 %m, 1
; CHECK-NOT: _phirc
; CHECK: add i64 %limit, -1
; REDUCE-LABEL: define internal void @diffeproduct(
; REDUCE: invertloop:
; REDUCE: icmp eq i64 %m, 1

declare void @__enzyme_autodiff(...)

define double @product(ptr nocapture readonly %x, i64 %m, i64 %n, i64 %k) {
entry:
  %first = icmp eq i64 %m, 1
  br i1 %first, label %merge, label %left

left:
  %a = add i64 %m, 1
  br label %merge

merge:
  %width = phi i64 [ %n, %entry ], [ %a, %left ]
  %second = icmp eq i64 %width, 1
  br i1 %second, label %right, label %loop.pre

right:
  %b = add i64 %k, 2
  br label %loop.pre

loop.pre:
  %limit = phi i64 [ %b, %right ], [ %width, %merge ]
  br label %loop

loop:
  %i = phi i64 [ 0, %loop.pre ], [ %next, %loop ]
  %p = phi double [ 1.0, %loop.pre ], [ %mul, %loop ]
  %addr = getelementptr double, ptr %x, i64 %i
  %value = load double, ptr %addr
  %mul = fmul double %p, %value
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %limit
  br i1 %done, label %exit, label %loop

exit:
  ret double %mul
}

define void @gradient(ptr %x, ptr %dx, i64 %m, i64 %n, i64 %k) {
  call void (...) @__enzyme_autodiff(ptr @product, ptr %x, ptr %dx, i64 %m, i64 %n, i64 %k)
  ret void
}
