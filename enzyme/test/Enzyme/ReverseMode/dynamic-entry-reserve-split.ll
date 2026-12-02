; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-zero-cache=true -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-cache-bytes=65536 -passes="enzyme,verify" -S | %lli -

; The loop of dynamic-entry-reserve.ll through a split derivative. The
; augmented pass allocates the cache where the loop is entered and replaces
; that buffer when the loop outgrows it, so its tape must carry the buffer the
; allocator returned last, not the one allocated at the entry: the reverse pass
; reads the cached values through the tape and frees what it finds there.

declare { ptr, i32 } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

define i32 @scaled(ptr noalias %x, i64 %n, double %limit, ptr noalias %out) {
entry:
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%inext, %next]
  %s = phi double [0.0, %entry], [%snext, %next]
  %p = getelementptr double, ptr %x, i64 %i
  %v = load double, ptr %p, align 8
  %bad = fcmp ogt double %v, %limit
  br i1 %bad, label %error, label %next
next:
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %snext = fadd double %s, %sq
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  store double %snext, ptr %out, align 8
  ret i32 0
error:
  ret i32 1
}

define i32 @test(ptr %x, ptr %dx, i64 %n, double %limit, ptr %out, ptr %dout) {
  %aug = call { ptr, i32 } (ptr, ...) @__enzyme_augmentfwd(ptr @scaled, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %tape = extractvalue { ptr, i32 } %aug, 0
  %status = extractvalue { ptr, i32 } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @scaled, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %tape)
  ret i32 %status
}

; The tape's slot of the cache is written in the loop, after the allocator,
; with the buffer it returned.
; CHECK-LABEL: define internal { ptr, i32 } @augmented_scaled(
; CHECK: %malloccall{{.*}} = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK: loop:
; CHECK: %[[past:.+]] = icmp ugt i64 %iv.next, %{{.+}}
; CHECK-NEXT: %[[count:.+]] = select i1 %[[past]], i64 %iv.next, i64 0
; CHECK: __enzyme_exponentialallocation.exit:
; CHECK-NEXT: %[[buffer:.+]] = phi ptr [ %{{.+}}, %grow.i ], [ %{{.+}}, %loop ]
; CHECK-NEXT: store ptr %[[buffer]], ptr %{{.+}}

; A realloc that always moves the buffer and overwrites the one it leaves, so
; that a pointer kept from before a growth reads wrong values wherever the
; allocator of the host would have put the new buffer. The cache's allocator
; only ever doubles a buffer, so the old one holds half of the new size.
declare ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

define ptr @realloc(ptr %old, i64 %bytes) {
entry:
  %new = call ptr @malloc(i64 %bytes)
  %none = icmp eq ptr %old, null
  br i1 %none, label %done, label %move
move:
  %kept = lshr i64 %bytes, 1
  call void @llvm.memcpy.p0.p0.i64(ptr %new, ptr %old, i64 %kept, i1 false)
  call void @llvm.memset.p0.i64(ptr %old, i8 -1, i64 %kept, i1 false)
  call void @free(ptr %old)
  br label %done
done:
  ret ptr %new
}

@x = global [20000 x double] zeroinitializer
@dx = global [20000 x double] zeroinitializer
@out = global double 0.0
@dout = global double 1.0

define void @fill(i64 %n) {
entry:
  call void @llvm.memset.p0.i64(ptr @dx, i8 0, i64 160000, i1 false)
  store double 1.0, ptr @dout
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%inext, %loop]
  %p = getelementptr double, ptr @x, i64 %i
  %xi = sitofp i64 %i to double
  %v = fadd double %xi, 1.0
  store double %v, ptr %p
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, %n
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; The derivative of the sum of squares of x[0..k) with x[i] = i + 1 is
; 2 * (i + 1) at i < k and zero beyond.
define i1 @expect(i64 %k, i64 %at) {
  %p = getelementptr double, ptr @dx, i64 %at
  %g = load double, ptr %p
  %inside = icmp ult i64 %at, %k
  %ai = sitofp i64 %at to double
  %a1 = fadd double %ai, 1.0
  %two = fmul double %a1, 2.0
  %want = select i1 %inside, double %two, double 0.0
  %ok = fcmp oeq double %g, %want
  ret i1 %ok
}

; Four calls: 32 iterations, which the reservation just covers; 33, one past
; the 32 iterations of one double that 256 bytes hold, so the buffer is replaced
; once; 20000, which replaces it ten times (twice with the 64 KiB of the last
; RUN line, which hold 8192 iterations); and a bound of 10^11 that the loop
; leaves at its third element through the error, whose derivative is zero.
define i32 @main() {
  call void @fill(i64 20000)
  %sa = call i32 @test(ptr @x, ptr @dx, i64 32, double 1.0e+300, ptr @out, ptr @dout)
  %a0 = call i1 @expect(i64 32, i64 0)
  %a1 = call i1 @expect(i64 32, i64 31)
  %a2 = call i1 @expect(i64 32, i64 32)
  call void @fill(i64 20000)
  %sb = call i32 @test(ptr @x, ptr @dx, i64 33, double 1.0e+300, ptr @out, ptr @dout)
  %b0 = call i1 @expect(i64 33, i64 0)
  %b1 = call i1 @expect(i64 33, i64 31)
  %b2 = call i1 @expect(i64 33, i64 32)
  %b3 = call i1 @expect(i64 33, i64 33)
  call void @fill(i64 20000)
  %sc = call i32 @test(ptr @x, ptr @dx, i64 20000, double 1.0e+300, ptr @out, ptr @dout)
  %c0 = call i1 @expect(i64 20000, i64 0)
  %c1 = call i1 @expect(i64 20000, i64 32)
  %c2 = call i1 @expect(i64 20000, i64 8192)
  %c3 = call i1 @expect(i64 20000, i64 19999)
  call void @fill(i64 20000)
  %sd = call i32 @test(ptr @x, ptr @dx, i64 100000000000, double 2.5, ptr @out, ptr @dout)
  %d0 = call i1 @expect(i64 0, i64 0)
  %d1 = call i1 @expect(i64 0, i64 1)
  %d2 = call i1 @expect(i64 0, i64 2)
  %returned.a = icmp eq i32 %sa, 0
  %returned.b = icmp eq i32 %sb, 0
  %returned.c = icmp eq i32 %sc, 0
  %refused.d = icmp eq i32 %sd, 1
  %r0 = and i1 %a0, %a1
  %r1 = and i1 %r0, %a2
  %r2 = and i1 %r1, %b0
  %r3 = and i1 %r2, %b1
  %r4 = and i1 %r3, %b2
  %r5 = and i1 %r4, %b3
  %r6 = and i1 %r5, %c0
  %r7 = and i1 %r6, %c1
  %r8 = and i1 %r7, %c2
  %r9 = and i1 %r8, %c3
  %r10 = and i1 %r9, %d0
  %r11 = and i1 %r10, %d1
  %r12 = and i1 %r11, %d2
  %r13 = and i1 %r12, %returned.a
  %r14 = and i1 %r13, %returned.b
  %r15 = and i1 %r14, %returned.c
  %all = and i1 %r15, %refused.d
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
