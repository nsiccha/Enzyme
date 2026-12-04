; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-unbounded-cache-initial-iterations=0 -passes="enzyme,verify" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=START
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-caches=false -passes="enzyme,verify" -S | %lli -

; The outer loop's length is read through memory that the function gives back
; before it returns. The augmented pass may reserve room for that many
; iterations where it enters the loop. The reverse pass has its own cache, of
; the inner loop's iteration counts. It keeps the loop test's value (%last)
; from the tape but neither %n nor %box, and must not ask for them to reserve
; that cache: this stopped with "Illegal replace ficticious phi".
; That cache grows as it does for a loop without a bound. By default it starts
; with -enzyme-unbounded-cache-initial-iterations, a constant: sixteen
; eight-byte counts (START). The first run turns that start off, so no
; allocation made where the loop is entered remains in the reverse pass.

declare { ptr, i32 } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

@length = global i64 0
@box = global i64 0

define ptr @acquire() noinline nofree nosync nounwind willreturn "enzyme_inactive" {
entry:
  %n = load i64, ptr @length, align 8
  store i64 %n, ptr @box, align 8
  ret ptr @box
}

define void @release(ptr %box) noinline nofree nosync nounwind willreturn "enzyme_inactive" {
entry:
  store i64 -1, ptr %box, align 8
  ret void
}

; Squares each entry until it is at most limit, and adds the squares.
define i32 @f(ptr noalias %x, double %limit, ptr noalias %out) {
entry:
  %box = call ptr @acquire()
  %n = load i64, ptr %box, align 8
  %last = add i64 %n, -1
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %latch]
  %s = phi double [0.0, %entry], [%t2, %latch]
  %p = getelementptr double, ptr %x, i64 %i
  br label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %t = phi double [%s, %outer], [%t2, %inner]
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %t2 = fadd double %t, %sq
  %jnext = add nuw nsw i64 %j, 1
  %more = fcmp ogt double %sq, %limit
  br i1 %more, label %inner, label %check
check:
  %bad = fcmp ogt double %t2, 1.0e30
  br i1 %bad, label %error, label %latch
latch:
  %inext = add nuw nsw i64 %i, 1
  %stop = icmp eq i64 %inext, %last
  br i1 %stop, label %exit, label %outer
exit:
  store double %t2, ptr %out, align 8
  call void @release(ptr %box)
  ret i32 0
error:
  call void @release(ptr %box)
  ret i32 1
}

; CHECK-LABEL: define internal { ptr, i32 } @augmented_f(
; CHECK: call ptr @acquire()
; CHECK: call void @release(

; CHECK-LABEL: define internal void @diffef(
; CHECK-NOT: @acquire
; CHECK-NOT: @box
; CHECK-NOT: entrycache
; CHECK-NOT: load i64, ptr %box
; CHECK: ret void

; START-LABEL: define internal void @diffef(
; START-NOT: @acquire
; START-NOT: @box
; START-NOT: load i64, ptr %box
; START: call noalias nonnull ptr @malloc(i64 128)
; START-NOT: @acquire
; START-NOT: @box
; START-NOT: load i64, ptr %box
; START: ret void

define i32 @test(ptr %x, ptr %dx, double %limit, ptr %out, ptr %dout) {
  %aug = call { ptr, i32 } (ptr, ...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %tape = extractvalue { ptr, i32 } %aug, 0
  %status = extractvalue { ptr, i32 } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @f, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %tape)
  ret i32 %status
}

@x = global [50 x double] zeroinitializer
@dx = global [50 x double] zeroinitializer
@out = global double 0.0
@dout = global double 1.0

; Even entries are 0.5, which takes two squarings to reach 0.1 and has the
; derivative 2 * 0.5 + 4 * 0.5^3 = 1.5. Odd entries are 0.25, which takes one
; and has the derivative 0.5.
define void @fill() {
entry:
  store double 1.0, ptr @dout
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%inext, %loop]
  %odd = trunc i64 %i to i1
  %v = select i1 %odd, double 2.5e-1, double 5.0e-1
  %p = getelementptr double, ptr @x, i64 %i
  store double %v, ptr %p
  %dp = getelementptr double, ptr @dx, i64 %i
  store double 0.0, ptr %dp
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 50
  br i1 %done, label %end, label %loop
end:
  ret void
}

define i1 @expect(i64 %at, double %want) {
  %p = getelementptr double, ptr @dx, i64 %at
  %g = load double, ptr %p
  %ok = fcmp oeq double %g, %want
  ret i1 %ok
}

; The loop runs @length - 1 iterations: 4, and 40, past the 32 that the
; reservation holds.
define i32 @main() {
  call void @fill()
  store i64 5, ptr @length
  %sa = call i32 @test(ptr @x, ptr @dx, double 1.0e-1, ptr @out, ptr @dout)
  %a0 = call i1 @expect(i64 0, double 1.5)
  %a1 = call i1 @expect(i64 3, double 5.0e-1)
  %a2 = call i1 @expect(i64 4, double 0.0)
  call void @fill()
  store i64 41, ptr @length
  %sb = call i32 @test(ptr @x, ptr @dx, double 1.0e-1, ptr @out, ptr @dout)
  %b0 = call i1 @expect(i64 0, double 1.5)
  %b1 = call i1 @expect(i64 33, double 5.0e-1)
  %b2 = call i1 @expect(i64 38, double 1.5)
  %b3 = call i1 @expect(i64 39, double 5.0e-1)
  %b4 = call i1 @expect(i64 40, double 0.0)
  %returned.a = icmp eq i32 %sa, 0
  %returned.b = icmp eq i32 %sb, 0
  %r0 = and i1 %a0, %a1
  %r1 = and i1 %r0, %a2
  %r2 = and i1 %r1, %b0
  %r3 = and i1 %r2, %b1
  %r4 = and i1 %r3, %b2
  %r5 = and i1 %r4, %b3
  %r6 = and i1 %r5, %b4
  %r7 = and i1 %r6, %returned.a
  %all = and i1 %r7, %returned.b
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
