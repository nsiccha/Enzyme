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
; stores into it. So a later write through a differentiable pointer cannot
; overwrite that memory, whatever it stores (a differentiable value, a
; constant, a memset or a memcpy, here or in a callee), and @dot reloads the
; doubles of %x in its reverse pass instead of caching them. A later write
; through a constant pointer, which may be another constant argument sharing
; memory with %x, or a volatile one, still makes it cache them.
; The same holds for a pointer of constant origin kept in a field of a stack
; slot beside differentiable pointers and read back, as Julia does with the
; fields of a constant argument, as long as the slot's address goes nowhere
; that could hand back what the field holds.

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
; far as alias analysis can tell. Squaring the result keeps the call split:
; the derivative of the square needs %r before the reverse pass of the call,
; which could otherwise run together with its forward pass, before the store.
define double @activestore(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  %sq = fmul double %r, %r
  ret double %sq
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
  %sq = fmul double %r, %r
  ret double %sq
}

; A later store of a constant into %out.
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

; Zeroes n doubles at %out.
define void @zero(double* %out, i64 %n) {
entry:
  %p = bitcast double* %out to i8*
  %bytes = shl i64 %n, 3
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %bytes, i1 false)
  ret void
}

; A later memset of %out.
define double @memsetafter(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  %p = bitcast double* %out to i8*
  %bytes = shl i64 %n, 3
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %bytes, i1 false)
  ret double %r
}

; A later call that zeroes %out with a memset.
define double @zerocall(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  call void @zero(double* %out, i64 %n)
  ret double %r
}

; A later memcpy into %out.
define double @memcpyafter(double** %xp, double %w, i64 %n, double* %out, double* %src) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  %p = bitcast double* %out to i8*
  %q = bitcast double* %src to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* %p, i8* %q, i64 8, i1 false)
  ret double %r
}

; A later volatile memset of %out.
define double @volatilememset(double** %xp, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  %p = bitcast double* %out to i8*
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 8, i1 true)
  ret double %r
}

; A later store of a constant through %c, a constant argument that may share
; memory with **%xp: the caller checks only that constant arguments share no
; memory with the others.
define double @constpointerstore(double** %xp, double %w, i64 %n, double* %out, double* %c) {
entry:
  %r = call double @dot(double** %xp, double %w, i64 %n)
  store double 1.000000e+00, double* %c, align 8, !tbaa !6
  ret double %r
}

; A later store of a differentiable value after a call that reads a constant
; argument directly.
define double @directactivestore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double %r, double* %out, align 8, !tbaa !6
  %sq = fmul double %r, %r
  ret double %sq
}

; The same with a later store of a constant.
define double @directconstantstore(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  store double 1.000000e+00, double* %out, align 8, !tbaa !6
  ret double %r
}

; %x kept in a stack slot beside %out and read back before the call. The slot's
; address goes only to an inactive call that does not return, such as Julia's
; throw of a bounds error, so the field holds %x alone. A later memset of %out.
define double @slotmemset(double* %x, double %w, i64 %n, double* %out) {
entry:
  %slot = alloca { double*, double* }, align 8
  %f0 = getelementptr inbounds { double*, double* }, { double*, double* }* %slot, i64 0, i32 0
  %f1 = getelementptr inbounds { double*, double* }, { double*, double* }* %slot, i64 0, i32 1
  store double* %x, double** %f0, align 8, !tbaa !2
  store double* %out, double** %f1, align 8, !tbaa !2
  %bad = icmp slt i64 %n, 0
  br i1 %bad, label %error, label %ok

error:
  call void @throwslot(double** %f1)
  unreachable

ok:
  %xs = load double*, double** %f0, align 8, !tbaa !2, !enzyme_inactive !8
  %r = call double @dotdirect(double* %xs, double %w, i64 %n)
  %p = bitcast double* %out to i8*
  %bytes = shl i64 %n, 3
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %bytes, i1 false)
  ret double %r
}

; The same, but the slot's address goes to a call that returns, which could
; read the field and hand back what it reads as an active value.
define double @slotreturns(double* %x, double %w, i64 %n, double* %out) {
entry:
  %slot = alloca { double*, double* }, align 8
  %f0 = getelementptr inbounds { double*, double* }, { double*, double* }* %slot, i64 0, i32 0
  %f1 = getelementptr inbounds { double*, double* }, { double*, double* }* %slot, i64 0, i32 1
  store double* %x, double** %f0, align 8, !tbaa !2
  store double* %out, double** %f1, align 8, !tbaa !2
  call void @peekslot(double** %f1)
  %xs = load double*, double** %f0, align 8, !tbaa !2, !enzyme_inactive !8
  %r = call double @dotdirect(double* %xs, double %w, i64 %n)
  %p = bitcast double* %out to i8*
  %bytes = shl i64 %n, 3
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %bytes, i1 false)
  ret double %r
}

define void @test(double** %xp, double %w, i64 %n, double* %out, double* %dout, double* %x, double* %src, double* %dsrc, double* %c) {
entry:
  %r4 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directactivestore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r5 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @directconstantstore, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r0 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activestore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r1 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activecall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r2 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @constantstore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r3 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @constantcall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r6 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activecallpoll, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r7 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @activestorepoll, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r8 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @memsetafter, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r9 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @zerocall, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r10 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*, double*)* @memcpyafter, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout, metadata !"enzyme_dup", double* %src, double* %dsrc)
  %r11 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*)* @volatilememset, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r12 = call double (...) @__enzyme_autodiff(double (double**, double, i64, double*, double*)* @constpointerstore, metadata !"enzyme_const", double** %xp, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout, metadata !"enzyme_const", double* %c)
  %r13 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @slotmemset, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r14 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @slotreturns, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  ret void
}

declare double @__enzyme_autodiff(...)
declare void @llvm.memset.p0i8.i64(i8* nocapture writeonly, i8, i64, i1 immarg)
declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1 immarg)
declare void @throwslot(double** nocapture readonly) #0
declare void @peekslot(double** nocapture readonly) #1

attributes #0 = { nofree noreturn "enzyme_inactive" }
attributes #1 = { nofree "enzyme_inactive" }

@poll = global i8* null

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!2 = !{!3, !3, i64 0}
!3 = !{!"any pointer", !4, i64 0}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}
!8 = !{}

; After a later store of a differentiable value, @dotdirect keeps no cache: its
; reverse pass reloads x[i] from the constant argument.
; CHECK-LABEL: define internal { double } @diffedirectactivestore(
; CHECK:   %r = call fast double @augmented_dotdirect(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal double @augmented_dotdirect(
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffedotdirect(
; CHECK:   %xi_unwrap = load double, double* %xi.ptr_unwrap

; After a later store of a constant through %out as well (its augmented pass
; returns nothing, as nothing uses its result).
; CHECK-LABEL: define internal { double } @diffedirectconstantstore(
; CHECK:   call void @augmented_dotdirect.1(double* %x, double %w, i64 %n)
; CHECK-LABEL: define internal void @augmented_dotdirect.1(
; CHECK-NOT: @malloc
; CHECK:   ret void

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

; After a later store or call that writes a constant through %out, no cache
; either.
; CHECK-LABEL: define internal { double } @diffeconstantstore(
; CHECK:   call void @[[DOTVOID:augmented_dot[.0-9]*]](double** %xp, double %w, i64 %n)
; CHECK: define internal void @[[DOTVOID]](
; CHECK-NOT: @malloc
; CHECK:   ret void
; CHECK-LABEL: define internal { double } @diffeconstantcall(
; CHECK:   call void @[[DOTVOID]](double** %xp, double %w, i64 %n)

; An atomic load writes nothing, though LLVM counts a monotonic one as a write:
; after a later call that polls a safepoint, and after the same poll in this
; function, one augmented @dot without a cache still serves.
; CHECK-LABEL: define internal { double } @diffeactivecallpoll(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double } @diffeactivestorepoll(
; CHECK:   %r = call fast double @augmented_dot(double** %xp, double %w, i64 %n)

; After a later memset of %out, here or in a callee, and after a later memcpy
; into %out, no cache.
; CHECK-LABEL: define internal { double } @diffememsetafter(
; CHECK:   call void @[[DOTVOID]](double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double } @diffezerocall(
; CHECK:   call void @[[DOTVOID]](double** %xp, double %w, i64 %n)
; CHECK-LABEL: define internal { double } @diffememcpyafter(
; CHECK:   call void @[[DOTVOID]](double** %xp, double %w, i64 %n)

; After a later volatile memset of %out, and after a later store through the
; constant argument %c, every x[i] is cached.
; CHECK-LABEL: define internal { double } @diffevolatilememset(
; CHECK:   %r_augmented = call double* @[[DOTCACHE:augmented_dot[.0-9]*]](double** %xp, double %w, i64 %n)
; CHECK: define internal double* @[[DOTCACHE]](
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK-LABEL: define internal { double } @diffeconstpointerstore(
; CHECK:   %r_augmented = call double* @[[DOTCACHE2:augmented_dot[.0-9]*]](double** %xp, double %w, i64 %n)
; CHECK: define internal double* @[[DOTCACHE2]](
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(

; With %x read back from the slot whose address goes only to a call that does
; not return, the later memset of %out leaves the x[i] uncached; with the
; slot's address passed to a call that returns, they are cached.
; CHECK-LABEL: define internal { double } @diffeslotmemset(
; CHECK:   call void @[[SLOTVOID:augmented_dotdirect[.0-9]*]](double* %xs, double %w, i64 %n)
; CHECK: define internal void @[[SLOTVOID]](
; CHECK-NOT: @malloc
; CHECK:   ret void
; CHECK-LABEL: define internal { double } @diffeslotreturns(
; CHECK:   %r_augmented = call double* @[[SLOTCACHE:augmented_dotdirect[.0-9]*]](double* %xs, double %w, i64 %n)
; CHECK: define internal double* @[[SLOTCACHE]](
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(

; The caching decisions above relied on the caller's check, and the module says
; so, so that the caller knows to make it.
; CHECK: !{i32 2, !"enzyme_const_origin_relied", i32 1}
