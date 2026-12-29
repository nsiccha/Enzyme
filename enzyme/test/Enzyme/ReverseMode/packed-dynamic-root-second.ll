; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pack-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
;
; The derivative of a gradient whose caches are packed, where the outermost
; loop has no trip count at its entry.
;
; The table of such a cache has a single entry for that loop, which always
; starts at element 0. The reverse pass read that number back from the table,
; between the pointers to the buffers, as a pointer. In a function from Julia,
; the second derivative then could not tell that it is a number, lost the types
; of all offsets that are found with it, and ended with "cannot handle unknown
; binary operator".
;
; The reverse pass of @until reads one offset back, that of the row in the
; buffer of values.
;
; CHECK-LABEL: define internal void @diffeuntil(
; CHECK: invertrow.end:
; CHECK: ptrtoint
; CHECK-NOT: ptrtoint
; CHECK: ret void

declare void @__enzyme_autodiff(...)
declare void @__enzyme_fwddiff(...)

define i32 @checked(ptr noalias %x, ptr noalias readonly %lengths, i64 %n, double %limit, ptr noalias %out) {
entry:
  %has.rows = icmp sgt i64 %n, 0
  br i1 %has.rows, label %row, label %done
row:
  %i = phi i64 [0, %entry], [%inext, %row.end]
  %s0 = phi double [0.0, %entry], [%s2, %row.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.cells = icmp sgt i64 %len, 0
  br i1 %has.cells, label %cell, label %row.end
cell:
  %j = phi i64 [0, %row], [%jnext, %cell.next]
  %s = phi double [%s0, %row], [%snext, %cell.next]
  %p = getelementptr double, ptr %x, i64 %j
  %v = load double, ptr %p, align 8
  %bad = fcmp ogt double %v, %limit
  br i1 %bad, label %error, label %cell.next
cell.next:
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %snext = fadd double %s, %sq
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %row.end, label %cell
row.end:
  %s2 = phi double [%s0, %row], [%snext, %cell.next]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %done, label %row
done:
  %result = phi double [0.0, %entry], [%s2, %row.end]
  store double %result, ptr %out, align 8
  ret i32 0
error:
  ret i32 1
}

define void @until(ptr noalias %x, ptr noalias readonly %lengths, i64 %n, ptr noalias %out) {
entry:
  br label %row
row:
  %i = phi i64 [0, %entry], [%inext, %row.end]
  %s0 = phi double [0.0, %entry], [%s2, %row.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %stop = icmp eq i64 %len, 0
  br i1 %stop, label %done, label %cell
cell:
  %j = phi i64 [0, %row], [%jnext, %cell]
  %s = phi double [%s0, %row], [%snext, %cell]
  %p = getelementptr double, ptr %x, i64 %j
  %w = load double, ptr %p, align 8
  %sq = fmul double %w, %w
  store double %sq, ptr %p, align 8
  %snext = fadd double %s, %sq
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %row.end, label %cell
row.end:
  %s2 = phi double [%snext, %cell]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %done, label %row
done:
  %result = phi double [%s0, %row], [%s2, %row.end]
  store double %result, ptr %out, align 8
  ret void
}

define void @pairs(ptr noalias %x, ptr noalias %y, ptr noalias readonly %lengths, i64 %n, ptr noalias %out) {
entry:
  br label %row
row:
  %i = phi i64 [0, %entry], [%inext, %row.end]
  %s0 = phi double [0.0, %entry], [%s2, %row.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %stop = icmp eq i64 %len, 0
  br i1 %stop, label %done, label %cell
cell:
  %j = phi i64 [0, %row], [%jnext, %cell]
  %s = phi double [%s0, %row], [%snext, %cell]
  %p = getelementptr double, ptr %x, i64 %j
  %w = load double, ptr %p, align 8
  %q = getelementptr double, ptr %y, i64 %j
  %z = load double, ptr %q, align 8
  %prod = fmul double %w, %z
  %w2 = fmul double %w, %w
  %z2 = fmul double %z, %z
  store double %w2, ptr %p, align 8
  store double %z2, ptr %q, align 8
  %snext = fadd double %s, %prod
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %row.end, label %cell
row.end:
  %s2 = phi double [%snext, %cell]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %done, label %row
done:
  %result = phi double [%s0, %row], [%s2, %row.end]
  store double %result, ptr %out, align 8
  ret void
}

define void @gradient_checked(ptr %x, ptr %dx, ptr %lengths, i64 %n, double %limit, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @checked, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

define void @gradient_pairs(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %lengths, i64 %n, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @pairs, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

define void @gradient_until(ptr %x, ptr %dx, ptr %lengths, i64 %n, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @until, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

define void @second_checked(i64 %n) {
  call void (...) @__enzyme_fwddiff(ptr @gradient_checked, metadata !"enzyme_dup", ptr @x, ptr @tx, metadata !"enzyme_dup", ptr @dx, ptr @ddx, metadata !"enzyme_const", ptr @lengths, metadata !"enzyme_const", i64 %n, metadata !"enzyme_const", double 1.0e+300, metadata !"enzyme_dup", ptr @out, ptr @tout, metadata !"enzyme_dup", ptr @dout, ptr @tdout)
  ret void
}

define void @second_until(i64 %n) {
  call void (...) @__enzyme_fwddiff(ptr @gradient_until, metadata !"enzyme_dup", ptr @x, ptr @tx, metadata !"enzyme_dup", ptr @dx, ptr @ddx, metadata !"enzyme_const", ptr @stopped, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr @out, ptr @tout, metadata !"enzyme_dup", ptr @dout, ptr @tdout)
  ret void
}

define void @second_pairs(i64 %n) {
  call void (...) @__enzyme_fwddiff(ptr @gradient_pairs, metadata !"enzyme_dup", ptr @x, ptr @tx, metadata !"enzyme_dup", ptr @dx, ptr @ddx, metadata !"enzyme_dup", ptr @y, ptr @ty, metadata !"enzyme_dup", ptr @dy, ptr @ddy, metadata !"enzyme_const", ptr @stopped, metadata !"enzyme_const", i64 %n, metadata !"enzyme_dup", ptr @out, ptr @tout, metadata !"enzyme_dup", ptr @dout, ptr @tdout)
  ret void
}

@lengths = constant [6 x i64] [i64 3, i64 0, i64 1, i64 4, i64 2, i64 5]
@stopped = constant [6 x i64] [i64 3, i64 1, i64 4, i64 2, i64 0, i64 5]
@ones = constant [5 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@direction = constant [5 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0]
@x = global [5 x double] zeroinitializer
@tx = global [5 x double] zeroinitializer
@dx = global [5 x double] zeroinitializer
@ddx = global [5 x double] zeroinitializer
@y = global [5 x double] zeroinitializer
@ty = global [5 x double] zeroinitializer
@dy = global [5 x double] zeroinitializer
@ddy = global [5 x double] zeroinitializer
@out = global double 0.0
@tout = global double 0.0
@dout = global double 0.0
@tdout = global double 0.0

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @memcmp(ptr, ptr, i64)

define void @reset() {
  call void @llvm.memcpy.p0.p0.i64(ptr @x, ptr @ones, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @tx, ptr @direction, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @dx, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @ddx, i8 0, i64 40, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr @y, ptr @ones, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @ty, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @dy, i8 0, i64 40, i1 false)
  call void @llvm.memset.p0.i64(ptr @ddy, i8 0, i64 40, i1 false)
  store double 1.0, ptr @dout
  store double 0.0, ptr @tdout
  ret void
}

; An element squared in k rows adds x^2 + x^4 + ... + x^(2^k) to the sum. At 1,
; the second derivative is the sum of 2^m (2^m - 1) for m from 1 to k: 2, 14, 70,
; 310, 1302. The direction is 1, 2, 3, 4, 5. For @pairs, whose sum of (x y)^(2^m)
; starts at m = 0, k rows give 0, 2, 14, 70.
@want.checked = constant [5 x double] [double 1302.0, double 620.0, double 210.0, double 56.0, double 10.0]
@want.until = constant [5 x double] [double 310.0, double 140.0, double 42.0, double 8.0, double 0.0]
@want.pairs = constant [5 x double] [double 70.0, double 28.0, double 6.0, double 0.0, double 0.0]

define i32 @main() {
  call void @reset()
  call void @second_checked(i64 6)
  %a = call i32 @memcmp(ptr @ddx, ptr @want.checked, i64 40)
  call void @reset()
  call void @second_until(i64 6)
  %b = call i32 @memcmp(ptr @ddx, ptr @want.until, i64 40)
  call void @reset()
  call void @second_pairs(i64 6)
  %c = call i32 @memcmp(ptr @ddx, ptr @want.pairs, i64 40)
  %ab = or i32 %a, %b
  %wrong = or i32 %ab, %c
  %is.wrong = icmp ne i32 %wrong, 0
  %status = zext i1 %is.wrong to i32
  ret i32 %status
}
