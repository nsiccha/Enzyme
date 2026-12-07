; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; In a module flagged enzyme_const_args_disjoint, a later call counts as a
; write of differentiable data alone when the callee stores only floating-point
; data through pointers its own activity analysis holds active. That needs the
; callee's type analysis, which nothing else runs for a callee whose derivative
; is not made from its code, such as an inactive call or one with a custom
; derivative (Julia 1.10's x^y in Enzyme.jl). Its code may not be analyzable:
; @setbits reinterprets a double as a pointer, an illegal type analysis. A
; later inactive call of it counts as overwriting memory of constant origin, as
; without the flag, and its code is not analyzed.
;
; A callee that stores nothing outside memory it creates needs no analysis:
; @noisyone only throws, and a later call of it leaves @dot without a cache.
; Neither does enzyme_ta_norecur alone change anything: Enzyme.jl marks every
; Julia function so, and @setscaled, which stores a differentiable value, is
; still taken not to overwrite memory of constant origin.

; sum(x[i] * w): its derivative with respect to w reads every x[i] again.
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

; Reads a double through %v's bits taken as a pointer, and stores it into %out.
define void @setbits(double* %out, double %v) "enzyme_ta_norecur" {
entry:
  %b = bitcast double %v to i64
  %p = inttoptr i64 %b to double*
  %y = load double, double* %p, align 8, !tbaa !6
  store double %y, double* %out, align 8, !tbaa !6
  ret void
}

; Stores a differentiable value into the storage of its first argument.
define void @setscaled(double* %out, double %v) "enzyme_ta_norecur" {
entry:
  %v2 = fmul double %v, 2.000000e+00
  store double %v2, double* %out, align 8, !tbaa !6
  ret void
}

; Throws when %v is negative, and writes nothing else.
define void @noisyone(double %v) {
entry:
  %neg = fcmp olt double %v, 0.000000e+00
  br i1 %neg, label %throw, label %done

throw:
  call void @throwit() #0
  unreachable

done:
  ret void
}

declare void @throwit() #0

; A later inactive call of @setbits, which writes %out.
define double @inactivecall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @setbits(double* %out, double %r) "enzyme_inactive"
  ret double %r
}

; A later call of @noisyone, then a store of a differentiable value.
define double @throwingcall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @noisyone(double %r)
  store double %r, double* %out, align 8, !tbaa !6
  ret double %r
}

; A later call of @setscaled.
define double @norecurcall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @setscaled(double* %out, double %r)
  ret double %r
}

define void @test(double** %xp, double %w, i64 %n, double* %out, double* %dout) {
entry:
  %r0 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @inactivecall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r1 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @throwingcall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r2 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @norecurcall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  ret void
}

declare double @__enzyme_autodiff(...)

attributes #0 = { noreturn nounwind }

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}

; After the inactive call of @setbits, every x[i] is cached.
; CHECK-LABEL: define internal { double } @diffeinactivecall(
; CHECK:   %r_augmented = call { double*, double } @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double*, double } @augmented_dot(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK:   store double %xi, double*

; After the call of @noisyone and a store of a differentiable value, none is.
; One augmented @dot without a cache serves this and the call of @setscaled.
; CHECK-LABEL: define internal { double } @diffethrowingcall(
; CHECK:   %r = call fast double @augmented_dot.[[DOT:[0-9]+]](double** %xp, double %w, i64 %n)
; CHECK: define internal double @augmented_dot.[[DOT]](
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffenorecurcall(
; CHECK:   %r = call fast double @augmented_dot.[[DOT]](double** %xp, double %w, i64 %n)

; The decisions without a cache relied on the caller's check.
; CHECK: !{i32 2, !"enzyme_const_origin_relied", i32 1}
