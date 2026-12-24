; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The values read in the loop are cached by one copy ahead of it. The address
; the copy starts from, %x + 8 * (%n * %n + %k), is not computed outside the
; loop, so it is built there from the function's values.

declare void @__enzyme_autodiff(...)

define double @f(ptr noalias %x, i64 %n, i64 %k, i64 %m) {
entry:
  %n2 = mul nuw nsw i64 %n, %n
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %inc, %loop ]
  %acc = phi double [ 0.0, %entry ], [ %acc.next, %loop ]
  %off = add nuw nsw i64 %i, %k
  %idx = add nuw nsw i64 %off, %n2
  %p = getelementptr inbounds double, ptr %x, i64 %idx
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  %acc.next = fadd double %acc, %sq
  %inc = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inc, %m
  br i1 %done, label %exit, label %loop
exit:
  store double 0.0, ptr %x, align 8
  ret double %acc.next
}

define void @test(ptr %x, ptr %dx, i64 %n, i64 %k, i64 %m) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %n, i64 %k, i64 %m)
  ret void
}

; CHECK: define internal void @diffef(
; CHECK-NEXT: entry:
; CHECK-NEXT: %n2 = mul nuw nsw i64 %n, %n
; CHECK: %[[IDX:.+]] = add nuw nsw i64 %k, %n2
; CHECK-NEXT: %[[OFF:.+]] = shl i64 %[[IDX]], 3
; CHECK-NEXT: %[[START:.+]] = getelementptr i8, ptr %x, i64 %[[OFF]]
; CHECK: %malloccall = tail call noalias nonnull ptr @malloc(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %malloccall, ptr nonnull align 8 %[[START]], i64 %{{.+}}, i1 false)
; CHECK-NEXT: br label %loop
