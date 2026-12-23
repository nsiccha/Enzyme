; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The loop carries a position and a pointer in one aggregate, as an iterator over
; a view does. The reverse function builds the shadow of that aggregate again,
; and the shadow holds the new position %j1 itself. %j1 can be recomputed from
; %j, which is on the tape, and nothing else in the reverse pass uses %j1. The min
; cut used to drop it, which left the shadow without a value to insert ("Illegal
; replace ficticious phi").

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @f(ptr %x, ptr %out, ptr noalias %keep, i64 %n) {
entry:
  %init = insertvalue { i64, ptr } zeroinitializer, ptr %x, 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %latch ]
  %j = phi i64 [ 0, %entry ], [ %jn, %latch ]
  %state = phi { i64, ptr } [ %init, %entry ], [ %staten, %latch ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %sum1, %latch ]
  %p = extractvalue { i64, ptr } %state, 1
  %idx = add i64 %j, 7
  %q = getelementptr inbounds double, ptr %p, i64 %idx
  %v = load double, ptr %q, align 8
  %v2 = fmul double %v, %v
  %sum1 = fadd double %sum, %v2
  %kp = getelementptr inbounds i8, ptr %keep, i64 %i
  %k = load i8, ptr %kp, align 1
  %c = icmp eq i8 %k, 0
  br i1 %c, label %advance, label %latch

advance:
  %j1 = add i64 %j, 1
  %s0 = insertvalue { i64, ptr } zeroinitializer, i64 %j1, 0
  %s1 = insertvalue { i64, ptr } %s0, ptr %x, 1
  br label %latch

latch:
  %jn = phi i64 [ %j, %loop ], [ %j1, %advance ]
  %staten = phi { i64, ptr } [ %state, %loop ], [ %s1, %advance ]
  %i1 = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %loop

exit:
  store double %sum1, ptr %out, align 8
  ret void
}

define void @split(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %keep, i64 %n) {
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %keep, metadata !"enzyme_const", i64 %n)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, metadata !"enzyme_const", ptr %keep, metadata !"enzyme_const", i64 %n, ptr %t)
  ret void
}

; Nothing but %j is kept for the position.
; CHECK-LABEL: define internal void @diffef(
; CHECK:         %truetape = load { ptr, ptr, ptr }, ptr %tapeArg
; CHECK:       loop:
; CHECK:         %j = load i64, ptr
; CHECK:         %j1 = add i64 %j, 1
; CHECK-NEXT:    %"s0'ipiv" = insertvalue { i64, ptr } zeroinitializer, i64 %j1, 0
; CHECK-NEXT:    %"s1'ipiv" = insertvalue { i64, ptr } %"s0'ipiv", ptr %"x'", 1
