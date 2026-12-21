; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-print-perf -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S 2>&1 | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-group-packed-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-pack-dynamic-caches=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-reverse-entry=false -passes="enzyme,verify" -S | %lli -
;
; A counted loop over rows around a loop that can also leave when a value it
; computes is large, so the inner loop has no trip count at its entry. The
; inner loop carries a state t from one iteration to the next. Its reverse
; needs three values of each iteration, and asks for them in this order: the
; overwritten x[j], the overwritten index k, and the state t, a phi of the
; loop's header.
;
; The two floating-point values share one packed buffer, the index has
; another. Each buffer reserves the elements of an iteration at the top of the
; loop's header, the index's buffer first because it was made last. The state
; joins the floating-point buffer after the index's buffer exists, and its
; store must still follow the reserve of its own buffer: placed after the
; index's reserve it wrote through the address the table held before the
; iteration's reserve, which is null in the first iteration and one iteration
; short whenever the buffer is about to grow.
; CHECK: Ragged cache v: double, 2 chunks, packed
; CHECK: Ragged cache k: i64, 2 chunks, packed
; CHECK: Ragged cache t: double, 2 chunks, packed
; CHECK-LABEL: define internal void @differows(
; The integer buffer must start at null. A separate allocation from a
; previous call's size can be inactive when differentiating this reverse
; pass, while the loop-carried pointer needs a shadow. Use that size for
; the reservation only. Record the actual usage at the end of the nest.
; CHECK: %[[HINT:.+]] = load atomic i64, ptr @k_groupsizehint0 monotonic
; CHECK: row:
; CHECK: %k_groupcapacity.0 = phi i64 [ 0,
; CHECK: %k_groupbuffer.0 = phi ptr [ null,
; CHECK: cell:
; CHECK: %[[USED:.+]] = add nuw i64 %k_groupused.0,
; CHECK: %[[NEED:.+]] = call i64 @llvm.umax.i64(i64 %[[USED]], i64 %[[HINT]])
; CHECK: icmp ugt i64 %[[NEED]], %k_groupcapacity.1
; CHECK-NOT: store double %t,
; CHECK: __enzyme_reserve_ragged_cache_double.exit:
; The state is the second value of the record at the row's start plus the
; iteration, and is stored with no load of the table.
; CHECK-NOT: load
; CHECK: %[[at:.+]] = add nuw i64 %v_groupused.0, %iv1
; CHECK-NEXT: %[[record:.+]] = mul nuw i64 %[[at]], 2
; CHECK-NEXT: %[[field:.+]] = add nuw i64 %[[record]], 1
; CHECK-NEXT: %[[slot:.+]] = getelementptr inbounds double, ptr %{{.+}}, i64 %[[field]]
; CHECK-NEXT: store double %t, ptr %[[slot]], align 8
; CHECK: store atomic i64 %[[USED]], ptr @k_groupsizehint0 monotonic

declare void @__enzyme_autodiff(...)

define double @rows(ptr noalias %x, ptr noalias %y, ptr noalias %ks, ptr noalias readonly %lengths, i64 %n, double %stop) {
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
  %t = phi double [1.0, %row], [%tnext, %cell.next]
  %s = phi double [%s0, %row], [%snext, %cell.next]
  %a = fmul double %t, %t
  %p = getelementptr double, ptr %x, i64 %j
  %v = load double, ptr %p, align 8
  %kp = getelementptr i64, ptr %ks, i64 %j
  %k = load i64, ptr %kp, align 8
  %knext = add i64 %k, 1
  %kwrap = and i64 %knext, 3
  store i64 %kwrap, ptr %kp, align 8
  %yq = getelementptr double, ptr %y, i64 %k
  %u = load double, ptr %yq, align 8
  %sq = fmul double %u, %v
  store double %sq, ptr %p, align 8
  %tnext = fadd double %t, %sq
  %snext = fadd double %s, %a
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

define void @test(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %ks, ptr %lengths, i64 %n, double %stop) {
  call void (...) @__enzyme_autodiff(ptr @rows, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy, metadata !"enzyme_const", ptr %ks, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %stop)
  ret void
}

@lengths = constant [2 x i64] [i64 20, i64 3]
@ks = global [20 x i64] zeroinitializer
@x = global [20 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0]
@dx = global [20 x double] zeroinitializer
@y = global [4 x double] [double 1.0, double 1.0, double 1.0, double 1.0]
@dy = global [4 x double] zeroinitializer

; Rows of 20 and 3 cells; no product exceeds the stop value. Cell j of row 0
; multiplies x[j] by y[0] and of row 1 by y[1], and adds the product to the
; state, which starts at 1 in each row. The result is the sum of the squared
; states: t = 1 + j * y0 in row 0 and 1 + j * y0 * y1 in row 1, at x = 1.
;   d/dx[q] = the sum of 2 * (1 + j) over the cells j > q of both rows:
;             418 + 10 for q = 0, 414 + 6 for q = 1, 408 for q = 2, 0 for q = 19
;   d/dy[0] = the sum of 2 * (1 + j) * j, 5320 over row 0 and 16 over row 1
;   d/dy[1] = 16, d/dy[2] = 0
; Row 0 runs past the sixteen elements the buffers start with, so the state is
; also stored in an iteration that grows its buffer.
define i32 @check() {
  call void @test(ptr @x, ptr @dx, ptr @y, ptr @dy, ptr @ks, ptr @lengths, i64 2, double 100.0)
  %px1 = getelementptr double, ptr @dx, i64 1
  %px2 = getelementptr double, ptr @dx, i64 2
  %px19 = getelementptr double, ptr @dx, i64 19
  %py1 = getelementptr double, ptr @dy, i64 1
  %py2 = getelementptr double, ptr @dy, i64 2
  %dx0 = load double, ptr @dx
  %dx1 = load double, ptr %px1
  %dx2 = load double, ptr %px2
  %dx19 = load double, ptr %px19
  %dy0 = load double, ptr @dy
  %dy1 = load double, ptr %py1
  %dy2 = load double, ptr %py2
  %ok0 = fcmp oeq double %dx0, 428.0
  %ok1 = fcmp oeq double %dx1, 420.0
  %ok2 = fcmp oeq double %dx2, 408.0
  %ok3 = fcmp oeq double %dx19, 0.0
  %ok4 = fcmp oeq double %dy0, 5336.0
  %ok5 = fcmp oeq double %dy1, 16.0
  %ok6 = fcmp oeq double %dy2, 0.0
  %a1 = and i1 %ok0, %ok1
  %a2 = and i1 %a1, %ok2
  %a3 = and i1 %a2, %ok3
  %a4 = and i1 %a3, %ok4
  %a5 = and i1 %a4, %ok5
  %all = and i1 %a5, %ok6
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}

; Repeat with the learned sizes. All multipliers are one, so x and y
; already have their initial values.
define i32 @main() {
  %cold = call i32 @check()
  store [20 x i64] zeroinitializer, ptr @ks
  store [20 x double] zeroinitializer, ptr @dx
  store [4 x double] zeroinitializer, ptr @dy
  %warm = call i32 @check()
  %status = or i32 %cold, %warm
  ret i32 %status
}
