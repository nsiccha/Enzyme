; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; In a module that another derivative differentiates again (module flag
; enzyme_no_tape_arena), even with enzyme_const_args_disjoint, a later store of a differentiable value still makes
; @dotdirect cache the doubles of its constant argument (compare
; constoriginlaterwrite.ll, where it reads them again): an outer derivative
; cannot yet differentiate a tape that holds a pointer to constant memory.

; sum(x[i] * w): its derivative with respect to w reads every x[i] again.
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

; A later store of a differentiable value into %out, which may alias %x as far
; as alias analysis can tell. Squaring the result keeps the call split:
; the derivative of the square needs %r before the reverse pass of the call,
; which could otherwise run together with its forward pass, before the store.
define double @directactivestore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  %sq = fmul double %r, %r
  ret double %sq
}

define void @test(double %w, i64 %n, double* %out, double* %dout, double* %x) {
entry:
  %r = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directactivestore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  ret void
}

declare double @__enzyme_autodiff(...)

!llvm.module.flags = !{!0, !1}
!0 = !{i32 2, !"enzyme_no_tape_arena", i32 1}
!1 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}

; CHECK-LABEL: define internal { double } @diffedirectactivestore(
; CHECK:   %r_augmented = call { double*, double } @augmented_dotdirect(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal { double*, double } @augmented_dotdirect(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK:   store double %xi, double*
; CHECK-NOT: enzyme_const_origin_relied
