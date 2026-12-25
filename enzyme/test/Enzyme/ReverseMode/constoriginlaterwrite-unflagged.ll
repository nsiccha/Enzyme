; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; Without the module flag enzyme_const_args_disjoint nothing checks that the
; constant argument shares no memory with %out: it may hold a reference to the
; very buffer %out points to. So a later store of a differentiable value into
; %out still makes @dot and @dotdirect cache the doubles they read (compare
; constoriginlaterwrite.ll, where the flag lets them read them again).

; sum(x[i] * w), x loaded through the constant argument.
define double @dot(double** %xp, double %w, i64 %n) {
entry:
  %x = load double*, double** %xp, align 8, !tbaa !2
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %xi.ptr = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xi.ptr, align 8, !tbaa !6
  %t = fmul double %xi, %w
  %s.next = fadd double %s, %t
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s.next
}

; sum(x[i] * w) with %x itself the constant argument.
define double @dotdirect(double* %x, double %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %xi.ptr = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xi.ptr, align 8, !tbaa !6
  %t = fmul double %xi, %w
  %s.next = fadd double %s, %t
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s.next
}

; Squaring the result keeps the calls split: the derivative of the square needs
; %r before the reverse pass of the call, which could otherwise run together
; with its forward pass, before the store.
define double @activestore(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  %sq = fmul double %r, %r
  ret double %sq
}

define double @directactivestore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  %sq = fmul double %r, %r
  ret double %sq
}

define void @test(double** %xp, double %w, i64 %n, double* %out, double* %dout, double* %x) {
entry:
  %r0 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directactivestore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r1 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activestore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  ret void
}

declare double @__enzyme_autodiff(...)

!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}

; CHECK-LABEL: define internal { double } @diffedirectactivestore(
; CHECK:   %r_augmented = call { double*, double } @augmented_dotdirect(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal { double*, double } @augmented_dotdirect(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK:   store double %xi, double*
; CHECK-LABEL: define internal { double } @diffeactivestore(
; CHECK:   %r_augmented = call { double*, double } @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double*, double } @augmented_dot(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK:   store double %xi, double*
; CHECK-NOT: enzyme_const_origin_relied
