; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -enzyme-print-perf -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S 2>&1 | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pack-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -enzyme-pack-dynamic-caches=false -enzyme-print-perf -passes="enzyme" -S 2>&1 | FileCheck %s --check-prefix=UNPACKED
;
; A counted loop over rows around a loop that also leaves when a value it
; computes is large, so its trip count is only known when it exits. The
; overwritten values of all rows go to one growing buffer: each row records
; where it starts and reserves one more element per iteration, where it used
; to grow a buffer of its own with realloc on every entry.
; CHECK: Ragged cache v: double, 2 chunks, packed
; CHECK-LABEL: define internal void @differows(
; CHECK-NOT: realloc
; The table: one buffer and the start of each of the n rows.
; CHECK: %[[slots:.+]] = add i64 %n, 1
; CHECK: row:
; CHECK: %[[start:.+]] = inttoptr i64 %v_groupused.0 to ptr
; CHECK-NEXT: store ptr %[[start]], ptr %{{.+}}, align 8
; One comparison per iteration: the buffer's address and capacity are in
; registers, and only growth writes the table.
; CHECK: cell:
; CHECK: %[[need:.+]] = add nuw i64 %v_groupused.0, %iv.next2
; CHECK-NEXT: %[[full:.+]] = icmp ugt i64 %[[need]], %v_groupcapacity.1
; CHECK-NEXT: br i1 %[[full]], label %grow.i, label %__enzyme_reserve_ragged_cache_double.exit
; CHECK: grow.i:
; CHECK: store ptr %{{.+}}, ptr %{{.+}}, align 8
; CHECK-NEXT: br label %__enzyme_reserve_ragged_cache_double.exit
; The value is stored at the row's start plus the iteration, with no load.
; CHECK: __enzyme_reserve_ragged_cache_double.exit:
; CHECK: %[[at:.+]] = add nuw i64 %v_groupused.0, %iv1
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds double, ptr %{{.+}}, i64 %[[at]]
; CHECK-NEXT: store double %v, ptr %[[slot]], align 8
; CHECK-NOT: realloc
; CHECK-LABEL: define internal ptr @__enzyme_grow_ragged_cache_double(
; UNPACKED: Ragged cache v: double, 2 chunks, unpacked
; UNPACKED: @__enzyme_exponentialallocation

declare void @__enzyme_autodiff(...)

define double @rows(ptr noalias %x, ptr noalias readonly %lengths, i64 %n, double %stop) {
entry:
  %has.rows = icmp sgt i64 %n, 0
  br i1 %has.rows, label %row, label %exit
row:
  %i = phi i64 [0, %entry], [%inext, %row.end]
  %s0 = phi double [0.0, %entry], [%s2, %row.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  br label %cell
cell:
  %j = phi i64 [0, %row], [%jnext, %cell.next]
  %s = phi double [%s0, %row], [%snext, %cell.next]
  %p = getelementptr double, ptr %x, i64 %j
  %v = load double, ptr %p, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %p, align 8
  %snext = fadd double %s, %sq
  %jnext = add nuw nsw i64 %j, 1
  %large = fcmp ogt double %sq, %stop
  br i1 %large, label %row.end, label %cell.next
cell.next:
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %row.end, label %cell
row.end:
  %s2 = phi double [%snext, %cell], [%snext, %cell.next]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %exit, label %row
exit:
  %result = phi double [0.0, %entry], [%s2, %row.end]
  ret double %result
}

define void @test(ptr %x, ptr %dx, ptr %lengths, i64 %n, double %stop) {
  call void (...) @__enzyme_autodiff(ptr @rows, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %stop)
  ret void
}

@lengths = constant [4 x i64] [i64 3, i64 1, i64 4, i64 2]
@x = global [4 x double] [double 1.0, double 2.0, double 1.0, double 1.0]
@dx = global [4 x double] zeroinitializer

; Rows of 3, 1, 4 and 2 cells; a row ends early once a square exceeds 3.
; x[0] is squared in every row: its squares x^2 + x^4 + x^8 + x^16 have the
; derivative 2 + 4 + 8 + 16 = 30 at 1. x[1] = 2 ends the rows 0, 2 and 3 at
; their second cell: x^2 + x^4 + x^8 has the derivative 4 + 32 + 1024 = 1060
; at 2. No row reaches the other cells.
define i32 @main() {
  call void @test(ptr @x, ptr @dx, ptr @lengths, i64 4, double 3.0)
  %p1 = getelementptr double, ptr @dx, i64 1
  %p2 = getelementptr double, ptr @dx, i64 2
  %p3 = getelementptr double, ptr @dx, i64 3
  %d0 = load double, ptr @dx
  %d1 = load double, ptr %p1
  %d2 = load double, ptr %p2
  %d3 = load double, ptr %p3
  %ok0 = fcmp oeq double %d0, 30.0
  %ok1 = fcmp oeq double %d1, 1060.0
  %ok2 = fcmp oeq double %d2, 0.0
  %ok3 = fcmp oeq double %d3, 0.0
  %both = and i1 %ok0, %ok1
  %three = and i1 %both, %ok2
  %all = and i1 %three, %ok3
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
