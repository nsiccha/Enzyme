; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-print-perf -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S 2>&1 | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pack-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-reserve-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
;
; Loop nests whose outermost loop has no trip count at its entry.
;
; @checked returns an error code from inside the inner loop, as C and C++ code
; with index or status checks does. That exit leaves both loops, so neither
; has a trip count. @until stops its outer loop at a row of length zero and
; runs a counted inner loop.
;
; The table of such a cache has a fixed size (two buffers and one root entry,
; 24 bytes), so that a split derivative's tape can hold its address; the rows
; of the outermost loop are appended to a buffer like any other level. What
; that loop grows with realloc is a cache of its own alone: one value per row,
; grown as the row count doubles, once per call.
;
; Where the outer loop has an exit with a computable bound (@checked's count of
; rows), both are sized for that many rows where the loop is entered
; (-enzyme-reserve-dynamic-caches): the reserve in the row loop is then a second
; copy of the inlined reserver, and the cache of its own grows with realloc only
; past the reservation (dynamic-entry-reserve.ll).
;
; CHECK-DAG: Ragged cache v: double, 2 chunks, packed
; CHECK-DAG: Ragged cache w: double, 2 chunks, packed
; CHECK-LABEL: define internal void @diffechecked(
; CHECK: @malloc(i64 24)
; CHECK: row:
; CHECK: __enzyme_reserve_ragged_cache.exit{{[0-9]*}}:
; CHECK: cell:
; CHECK: __enzyme_reserve_ragged_cache_double.exit{{[0-9]*}}:
; CHECK: store double %v, ptr %{{.+}}, align 8
; CHECK-LABEL: define internal void @diffeuntil(
; CHECK-NOT: realloc
; CHECK: @malloc(i64 24)
; CHECK: row:
; CHECK: __enzyme_reserve_ragged_cache.exit{{[0-9]*}}:
; CHECK: __enzyme_grow_ragged_cache_double.exit{{[0-9]*}}:
; CHECK: store double %w, ptr %{{.+}}, align 8
; CHECK-NOT: realloc
; CHECK: ret void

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

define void @test_checked(ptr %x, ptr %dx, ptr %lengths, i64 %n, double %limit, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @checked, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %limit, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

define void @test_until(ptr %x, ptr %dx, ptr %lengths, i64 %n, ptr %out, ptr %dout) {
  call void (...) @__enzyme_autodiff(ptr @until, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

@lengths = constant [6 x i64] [i64 3, i64 0, i64 1, i64 4, i64 2, i64 5]
@stopped = constant [6 x i64] [i64 3, i64 1, i64 4, i64 2, i64 0, i64 5]
@x = global [5 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@dx = global [5 x double] zeroinitializer
@out = global double 0.0
@dout = global double 1.0

; An element squared in k rows adds x^2 + x^4 + ... + x^(2^k) to the sum,
; whose derivative at 1 is 2 + 4 + ... + 2^k = 2^(k+1) - 2.
define i1 @expect(double %d0, double %d1, double %d2, double %d3, double %d4) {
  %p1 = getelementptr double, ptr @dx, i64 1
  %p2 = getelementptr double, ptr @dx, i64 2
  %p3 = getelementptr double, ptr @dx, i64 3
  %p4 = getelementptr double, ptr @dx, i64 4
  %g0 = load double, ptr @dx
  %g1 = load double, ptr %p1
  %g2 = load double, ptr %p2
  %g3 = load double, ptr %p3
  %g4 = load double, ptr %p4
  %ok0 = fcmp oeq double %g0, %d0
  %ok1 = fcmp oeq double %g1, %d1
  %ok2 = fcmp oeq double %g2, %d2
  %ok3 = fcmp oeq double %g3, %d3
  %ok4 = fcmp oeq double %g4, %d4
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

; @checked runs the six rows 3, 0, 1, 4, 2, 5: the elements are squared in
; 5, 4, 3, 2 and 1 rows. @until stops at the fifth row of 3, 1, 4, 2, 0, 5:
; the elements are squared in 4, 3, 2, 1 and 0 rows. With x[2] = 3 and a limit
; of 2, @checked returns its error from the third cell of the first row: the
; result is never written, so every derivative is zero, and the reverse pass
; starts in the middle of both loops.
define i32 @main() {
  call void @test_checked(ptr @x, ptr @dx, ptr @lengths, i64 6, double 1.0e+300, ptr @out, ptr @dout)
  %ok.checked = call i1 @expect(double 62.0, double 30.0, double 14.0, double 6.0, double 2.0)
  call void @reset()
  call void @test_until(ptr @x, ptr @dx, ptr @stopped, i64 6, ptr @out, ptr @dout)
  %ok.until = call i1 @expect(double 30.0, double 14.0, double 6.0, double 2.0, double 0.0)
  call void @reset()
  %third = getelementptr double, ptr @x, i64 2
  store double 3.0, ptr %third
  call void @test_checked(ptr @x, ptr @dx, ptr @lengths, i64 6, double 2.0, ptr @out, ptr @dout)
  %ok.error = call i1 @expect(double 0.0, double 0.0, double 0.0, double 0.0, double 0.0)
  %both = and i1 %ok.checked, %ok.until
  %all = and i1 %both, %ok.error
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
