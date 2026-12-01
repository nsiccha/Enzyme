; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-reverse-entry=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -passes="enzyme,verify" -S | %lli -
;
; The reverse pass finds a packed cache's values through its table: the start
; of the current entry of the innermost chunk, and the buffer. Both stay the
; same in every iteration of the reverse of the chunk's outermost loop, so the
; reverse pass reads them once where that reverse is entered, which each exit
; of the loop does, and not at every use.

; Rows of cells in a split derivative. A cell above the limit returns from the
; middle of both loops: the inner loop has two exits, and the reverse of each
; reads the row's start and the buffer for the reverse of the inner loop.
; CHECK-LABEL: define internal void @diffechecked(
; CHECK: error:
; CHECK: ptrtoint ptr
; CHECK: br label %invertcell
; CHECK: invertcell.next:
; CHECK-NOT: ptrtoint
; CHECK-NOT: load ptr
; CHECK: br label %invertcell
; CHECK: invertrow.end.loopexit:
; CHECK: ptrtoint ptr

; A three-level ragged nest in a combined derivative: the reverse of the row's
; exit reads both levels of offsets once for all cells of the row.
; CHECK-LABEL: define internal void @diffenested(
; CHECK: invertcell:
; CHECK-NOT: ptrtoint
; CHECK-NOT: load ptr
; CHECK: invertrow.sum:
; CHECK: ptrtoint ptr
; CHECK: ptrtoint ptr

declare { ptr, i32 } @__enzyme_augmentfwd_checked(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)
declare void @__enzyme_autodiff(...)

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

define i32 @test_checked(ptr %x, ptr %dx, ptr %lengths, i64 %n, double %limit, ptr %out, ptr %dout) {
  %aug = call { ptr, i32 } (ptr, ...) @__enzyme_augmentfwd_checked(ptr @checked, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %tape = extractvalue { ptr, i32 } %aug, 0
  %status = extractvalue { ptr, i32 } %aug, 1
  call void (ptr, ...) @__enzyme_reverse(ptr @checked, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %tape)
  ret i32 %status
}

; Groups of rows of cells, every level of its own length. Each cell's value is
; read, then overwritten, and each row's product is scaled by its group's.
define double @nested(ptr noalias %x, ptr noalias readonly %groups, i64 %n) {
entry:
  br label %group
group:
  %g = phi i64 [0, %entry], [%gnext, %group.end]
  %t0 = phi double [0.0, %entry], [%t3, %group.end]
  %rowsptr = getelementptr ptr, ptr %groups, i64 %g
  %rowlens = load ptr, ptr %rowsptr
  %rows = load i64, ptr %rowlens
  %gscale = sitofp i64 %g to double
  %scale = fadd double %gscale, 1.0
  %has.rows = icmp sgt i64 %rows, 0
  br i1 %has.rows, label %row, label %group.end
row:
  %r = phi i64 [0, %group], [%rnext, %row.end]
  %t1 = phi double [%t0, %group], [%t2, %row.end]
  %r1 = add nuw nsw i64 %r, 1
  %lenptr = getelementptr i64, ptr %rowlens, i64 %r1
  %len = load i64, ptr %lenptr
  %has.cells = icmp sgt i64 %len, 0
  br i1 %has.cells, label %cell, label %row.end
cell:
  %c = phi i64 [0, %row], [%cnext, %cell]
  %prod = phi double [1.0, %row], [%prodn, %cell]
  %p = getelementptr double, ptr %x, i64 %c
  %v = load double, ptr %p, align 8
  %vs = fmul double %v, %scale
  %prodn = fmul double %prod, %vs
  %half = fmul double %v, 5.000000e-01
  store double %half, ptr %p, align 8
  %cnext = add nuw nsw i64 %c, 1
  %cells.done = icmp eq i64 %cnext, %len
  br i1 %cells.done, label %row.sum, label %cell
row.sum:
  %t1p = fadd double %t1, %prodn
  br label %row.end
row.end:
  %t2 = phi double [%t1, %row], [%t1p, %row.sum]
  %rnext = add nuw nsw i64 %r, 1
  %rows.done = icmp eq i64 %rnext, %rows
  br i1 %rows.done, label %group.end, label %row
group.end:
  %t3 = phi double [%t0, %group], [%t2, %row.end]
  %gnext = add nuw nsw i64 %g, 1
  %groups.done = icmp eq i64 %gnext, %n
  br i1 %groups.done, label %exit, label %group
exit:
  ret double %t3
}

define void @test_nested(ptr %x, ptr %dx, ptr %groups, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @nested, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %groups, i64 %n)
  ret void
}

; The inner loop's loads are cached by one copy of the row's cells, taken where
; the inner loop is entered: a cache of a single iteration of the outer loop's
; header, whose block is also that loop's header. Each row reads its own window
; of the cells, so a row that reads another row's copy gets other values.
; CHECK-LABEL: define internal void @diffesnapshots(
; CHECK: call void @llvm.memcpy.p0.p0.i64(ptr nonnull align 8 %{{.+}}, ptr nonnull align 8 %uglygep

define i64 @getSize(i64 %i) readonly nounwind {
  %p = getelementptr inbounds i64, ptr @sizes, i64 %i
  %s = load i64, ptr %p
  ret i64 %s
}

define void @snapshots(ptr noalias %data, i64 %n, ptr noalias %out) {
entry:
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %outer.end]
  %sz = call i64 @getSize(i64 %i) nounwind
  br label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %acc = phi double [0.0, %outer], [%accn, %inner]
  %k = add nuw nsw i64 %i, %j
  %p = getelementptr inbounds double, ptr %data, i64 %k
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  %accn = fadd double %acc, %sq
  %jnext = add nuw i64 %j, 1
  %done = icmp eq i64 %jnext, %sz
  br i1 %done, label %outer.end, label %inner
outer.end:
  %o = getelementptr inbounds double, ptr %out, i64 %i
  store double %accn, ptr %o, align 8
  %inext = add nuw nsw i64 %i, 1
  %fin = icmp eq i64 %inext, %n
  br i1 %fin, label %exit, label %outer
exit:
  store double 0.0, ptr %data, align 8
  ret void
}

define void @test_snapshots(ptr %data, ptr %ddata, i64 %n, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @snapshots, metadata !"enzyme_dup", ptr %data, ptr %ddata, i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

@sizes = constant [4 x i64] [i64 2, i64 3, i64 1, i64 4]
@z = global [7 x double] [double 1.0, double 2.0, double 3.0, double 4.0, double 5.0, double 6.0, double 7.0]
@dz = global [7 x double] zeroinitializer
@rowsum = global [4 x double] zeroinitializer
@drowsum = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]

@lengths = constant [6 x i64] [i64 3, i64 0, i64 1, i64 4, i64 2, i64 5]
@x = global [5 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@dx = global [5 x double] zeroinitializer
@out = global double 0.0
@dout = global double 1.0

; Group 0 has rows of 2 and 1 cells, group 1 has no rows, group 2 has rows of
; 0, 3 and 2 cells.
@g0 = constant [3 x i64] [i64 2, i64 2, i64 1]
@g1 = constant [1 x i64] [i64 0]
@g2 = constant [4 x i64] [i64 3, i64 0, i64 3, i64 2]
@groups = constant [3 x ptr] [ptr @g0, ptr @g1, ptr @g2]
@y = global [3 x double] [double 2.0, double 3.0, double 5.0]
@dy = global [3 x double] zeroinitializer

define i1 @expect(ptr %d, i64 %k, double %e) {
  %p = getelementptr double, ptr %d, i64 %k
  %g = load double, ptr %p
  %ok = fcmp oeq double %g, %e
  ret i1 %ok
}

define i1 @expect5(double %d0, double %d1, double %d2, double %d3, double %d4) {
  %ok0 = call i1 @expect(ptr @dx, i64 0, double %d0)
  %ok1 = call i1 @expect(ptr @dx, i64 1, double %d1)
  %ok2 = call i1 @expect(ptr @dx, i64 2, double %d2)
  %ok3 = call i1 @expect(ptr @dx, i64 3, double %d3)
  %ok4 = call i1 @expect(ptr @dx, i64 4, double %d4)
  %a = and i1 %ok0, %ok1
  %b = and i1 %a, %ok2
  %c = and i1 %b, %ok3
  %all = and i1 %c, %ok4
  ret i1 %all
}

define void @reset() {
  %p1 = getelementptr double, ptr @x, i64 1
  %p2 = getelementptr double, ptr @x, i64 2
  %p3 = getelementptr double, ptr @x, i64 3
  %p4 = getelementptr double, ptr @x, i64 4
  store double 1.0, ptr @x
  store double 1.0, ptr %p1
  store double 1.0, ptr %p2
  store double 1.0, ptr %p3
  store double 1.0, ptr %p4
  call void @llvm.memset.p0.i64(ptr @dx, i8 0, i64 40, i1 false)
  store double 1.0, ptr @dout
  ret void
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; @checked runs the six rows 3, 0, 1, 4, 2, 5 and squares every element it
; reads: the elements are squared in 5, 4, 3, 2 and 1 rows, and an element
; squared in k rows contributes 2 + 4 + ... + 2^k at 1. With x[2] = 3 and a
; limit of 2 it returns its error from the third cell of the first row, the
; result is never written and every derivative is zero.
;
; @nested with y = (2, 3, 5): a cell is halved after each use, and a row's
; product of k cells in group g is (g + 1)^k times the product of the cells.
; Group 0 adds y0 y1, then y0 / 2; group 2 adds 27 (y0 / 4) (y1 / 2) y2, then
; 9 (y0 / 8) (y1 / 4). The derivatives are
; y1 + 1/2 + 27 y1 y2 / 8 + 9 y1 / 32 = 54.96875,
; y0 + 27 y0 y2 / 8 + 9 y0 / 32 = 36.3125 and 27 y0 y1 / 8 = 20.25.
;
; @snapshots with cells 1 to 7 and rows of 2, 3, 1 and 4 cells starting at
; cells 0, 1, 2 and 3: cell m is read by 1, 2, 2, 2, 1, 1 and 1 rows, and its
; derivative is 2 m-th cell times that count.
define i32 @main() {
  %code = call i32 @test_checked(ptr @x, ptr @dx, ptr @lengths, i64 6, double 1.0e+300, ptr @out, ptr @dout)
  %returned = icmp eq i32 %code, 0
  %ok.gradient = call i1 @expect5(double 62.0, double 30.0, double 14.0, double 6.0, double 2.0)
  %ok.checked = and i1 %returned, %ok.gradient
  call void @reset()
  %third = getelementptr double, ptr @x, i64 2
  store double 3.0, ptr %third
  %failed = call i32 @test_checked(ptr @x, ptr @dx, ptr @lengths, i64 6, double 2.0, ptr @out, ptr @dout)
  %refused = icmp eq i32 %failed, 1
  %ok.zero = call i1 @expect5(double 0.0, double 0.0, double 0.0, double 0.0, double 0.0)
  %ok.error = and i1 %refused, %ok.zero
  call void @test_nested(ptr @y, ptr @dy, ptr @groups, i64 3)
  %n0 = call i1 @expect(ptr @dy, i64 0, double 54.96875)
  %n1 = call i1 @expect(ptr @dy, i64 1, double 36.3125)
  %n2 = call i1 @expect(ptr @dy, i64 2, double 20.25)
  %n01 = and i1 %n0, %n1
  %ok.nested = and i1 %n01, %n2
  call void @test_snapshots(ptr @z, ptr @dz, i64 4, ptr @rowsum, ptr @drowsum)
  %z0 = call i1 @expect(ptr @dz, i64 0, double 2.0)
  %z1 = call i1 @expect(ptr @dz, i64 1, double 8.0)
  %z2 = call i1 @expect(ptr @dz, i64 2, double 12.0)
  %z3 = call i1 @expect(ptr @dz, i64 3, double 16.0)
  %z4 = call i1 @expect(ptr @dz, i64 4, double 10.0)
  %z5 = call i1 @expect(ptr @dz, i64 5, double 12.0)
  %z6 = call i1 @expect(ptr @dz, i64 6, double 14.0)
  %z01 = and i1 %z0, %z1
  %z23 = and i1 %z2, %z3
  %z45 = and i1 %z4, %z5
  %z0123 = and i1 %z01, %z23
  %z456 = and i1 %z45, %z6
  %ok.snapshots = and i1 %z0123, %z456
  %both = and i1 %ok.checked, %ok.error
  %three = and i1 %both, %ok.nested
  %all = and i1 %three, %ok.snapshots
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
