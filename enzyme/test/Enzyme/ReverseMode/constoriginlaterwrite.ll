; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; The module flag enzyme_const_args_disjoint says that the caller checks,
; before each call, that memory reachable from the constant arguments shares no
; bytes with memory reachable from the other arguments (Enzyme.jl does so).
; A write after a call may overwrite memory the call read, so the call's
; augmented pass caches what its reverse pass reads from such memory. Under
; static activity, memory reached from a constant argument holds no
; differentiable values: activity analysis holds every pointer derived from a
; constant argument, or loaded through one, inactive without searching for
; stores into it. So a later write that stores differentiable data through a
; differentiable pointer cannot overwrite that memory, and @dot reloads the
; doubles of %x in its reverse pass instead of caching them. A later write of a
; constant still makes it cache them.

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

; Stores a differentiable value into the storage of its first argument.
define void @setscaled(double* %out, double %v) {
entry:
  %v2 = fmul double %v, 2.000000e+00
  store double %v2, double* %out, align 8, !tbaa !6
  ret void
}

; Polls a safepoint, as Julia does, with an atomic load that LLVM counts as a
; write, then stores a differentiable value into its first argument.
define void @setscaledpoll(double* %out, double %v) {
entry:
  %flag = load atomic i8*, i8** @poll monotonic, align 8
  %v2 = fmul double %v, 2.000000e+00
  store double %v2, double* %out, align 8, !tbaa !6
  ret void
}

; Stores a constant into the storage of its first argument.
define void @setone(double* %out) {
entry:
  store double 1.000000e+00, double* %out, align 8, !tbaa !6
  ret void
}

; A later store of a differentiable value into %out, which may alias **%xp as
; far as alias analysis can tell.
define double @activestore(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  ret double %r
}

; A later call that stores a differentiable value into %out.
define double @activecall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @setscaled(double* %out, double %r)
  ret double %r
}

; A later call that polls a safepoint before storing a differentiable value.
define double @activecallpoll(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @setscaledpoll(double* %out, double %r)
  ret double %r
}

; The same poll in this function, before a store of a differentiable value.
define double @activestorepoll(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  %flag = load atomic i8*, i8** @poll monotonic, align 8
  store double %r, double* %out, align 8, !tbaa !6
  ret double %r
}

; A later store of a constant into %out, which may overwrite **%xp.
define double @constantstore(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  store double 1.000000e+00, double* %out, align 8, !tbaa !6
  ret double %r
}

; A later call that stores a constant into %out.
define double @constantcall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @setone(double* %out)
  ret double %r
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

; A later store of a differentiable value after a call that reads a constant
; argument directly.
define double @directactivestore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  ret double %r
}

; The same with a later store of a constant.
define double @directconstantstore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double 1.000000e+00, double* %out, align 8, !tbaa !6
  ret double %r
}

define void @test(double** %xp, double %w, i64 %n, double* %out, double* %dout, double* %x) {
entry:
  %r4 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directactivestore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r5 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directconstantstore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r0 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activestore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r1 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activecall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r2 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @constantstore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r3 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @constantcall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r6 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activecallpoll, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r7 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activestorepoll, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  ret void
}

declare double @__enzyme_autodiff(...)

@poll = global i8* null

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}

; After a later store of a differentiable value, @dotdirect keeps no cache: its
; reverse pass reloads x[i] from the constant argument.
; CHECK-LABEL: define internal { double } @diffedirectactivestore(
; CHECK:   %r = call fast double @augmented_dotdirect(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal double @augmented_dotdirect(
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffedotdirect(
; CHECK:   %xi_unwrap = load double, double* %xi.ptr_unwrap

; After a later store of a constant it caches every x[i].
; CHECK-LABEL: define internal { double } @diffedirectconstantstore(
; CHECK:   %r_augmented = call double* @augmented_dotdirect.1(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal double* @augmented_dotdirect.1(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK:   store double %xi, double*

; The same for doubles read through a pointer loaded from the constant
; argument, after a later store and after a later call that stores a
; differentiable value: one augmented @dot without a cache serves both.
; CHECK-LABEL: define internal { double } @diffeactivestore(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal double @augmented_dot(
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffedot(
; CHECK:   %x = load double*, double** %xp
; CHECK:   %xi_unwrap = load double, double* %xi.ptr_unwrap
; CHECK-LABEL: define internal { double } @diffeactivecall(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK:   call { double } @diffesetscaled(double* %out, double* %"out'", double %r)

; After a later store or call that writes a constant, every x[i] is cached.
; The store carries the TBAA tag "double", which may alias x[i]'s; its augmented
; @dot is keyed by that tag, so the call, which carries none, gets another.
; CHECK-LABEL: define internal { double } @diffeconstantstore(
; CHECK:   %r_augmented = call double* @augmented_dot.3(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal double* @augmented_dot.3(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK-LABEL: define internal { double } @diffeconstantcall(
; CHECK:   %r_augmented = call double* @augmented_dot.5(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal double* @augmented_dot.5(
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(

; An atomic load writes nothing, though LLVM counts a monotonic one as a write:
; after a later call that polls a safepoint, and after the same poll in this
; function, one augmented @dot without a cache still serves.
; CHECK-LABEL: define internal { double } @diffeactivecallpoll(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double } @diffeactivestorepoll(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)

; The caching decisions above relied on the caller's check, and the module says
; so, so that the caller knows to make it.
; CHECK: !{i32 2, !"enzyme_const_origin_relied", i32 1}
