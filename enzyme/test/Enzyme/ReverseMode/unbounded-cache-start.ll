; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -mtriple=nvptx64-nvidia-cuda -passes="enzyme,verify" -S | sed '/^target triple/d;/^target datalayout/d' | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -mtriple=amdgcn-amd-amdhsa -passes="enzyme,verify" -S | sed '/^target triple/d;/^target datalayout/d' | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-unbounded-cache-initial-iterations=0 -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-unbounded-cache-initial-iterations=32 -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-zero-cache=true -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-cache-bytes=0 -passes="enzyme,verify" -S | %lli -

; Unbounded caches start at 16 iterations, within the 256-byte target,
; and retain their original geometric growth beyond that capacity.

declare void @__enzyme_autodiff(...)

define i32 @scaled(ptr noalias %x, double %limit, ptr noalias %out) {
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
  %done = fcmp oge double %v, %limit
  br i1 %done, label %exit, label %loop
exit:
  store double %snext, ptr %out, align 8
  ret i32 0
error:
  ret i32 1
}

define void @test(ptr %x, ptr %dx, double %limit, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @scaled, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK-LABEL: define internal void @diffescaled(
; CHECK: entry:
; CHECK: %[[start:[^ ]+]] = tail call noalias nonnull ptr @malloc(i64 128)
; CHECK: loop:
; CHECK: phi ptr [ %[[start]], %entry ]
; CHECK: %[[past:.+]] = icmp ugt i64 %iv.next, 16
; CHECK-NEXT: %[[count:.+]] = select i1 %[[past]], i64 %iv.next, i64 0
; CHECK: call i64 @llvm.ctpop.i64(i64 %[[count]])
; CHECK: grow.i:
; CHECK: call ptr @realloc(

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

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; Values loaded from x alone terminate this loop; SCEV cannot compute an
; exit bound. Cover the initial capacity and subsequent growth, plus an early
; error whose derivative is zero. The split test forces realloc to move so its
; tape cannot keep a stale pointer after growth.
define i32 @main() {
  call void @fill(i64 20000)
  call void @test(ptr @x, ptr @dx, double 16.0, ptr @out, ptr @dout)
  %a0 = call i1 @expect(i64 16, i64 0)
  %a1 = call i1 @expect(i64 16, i64 15)
  %a2 = call i1 @expect(i64 16, i64 16)
  call void @fill(i64 20000)
  call void @test(ptr @x, ptr @dx, double 20000.0, ptr @out, ptr @dout)
  %b0 = call i1 @expect(i64 20000, i64 0)
  %b1 = call i1 @expect(i64 20000, i64 15)
  %b2 = call i1 @expect(i64 20000, i64 16)
  %b3 = call i1 @expect(i64 20000, i64 19999)
  call void @fill(i64 20000)
  call void @test(ptr @x, ptr @dx, double 2.5, ptr @out, ptr @dout)
  %c0 = call i1 @expect(i64 0, i64 0)
  %c1 = call i1 @expect(i64 0, i64 1)
  %c2 = call i1 @expect(i64 0, i64 2)
  %r0 = and i1 %a0, %a1
  %r1 = and i1 %r0, %a2
  %r2 = and i1 %r1, %b0
  %r3 = and i1 %r2, %b1
  %r4 = and i1 %r3, %b2
  %r5 = and i1 %r4, %b3
  %r6 = and i1 %r5, %c0
  %r7 = and i1 %r6, %c1
  %all = and i1 %r7, %c2
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
