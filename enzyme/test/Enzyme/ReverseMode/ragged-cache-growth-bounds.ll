; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -enzyme-zero-cache=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=ZERO
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-zero-cache=true -passes="enzyme,verify" -S | %lli -
;
; The packed buffer of a ragged cache grows by malloc, memcpy and free. Its
; grower receives the old and the new capacity in elements and the element
; size, and forms the byte counts only once the new capacity is known to fit
; in PTRDIFF_MAX bytes: a larger one, and a malloc that fails, trap. The old
; capacity is checked first, on its own, so that a C compiler that the
; derivative is lowered to sees that the copy fits. GCC 15 warned
; -Wstringop-overflow on the memcpy when the byte counts were formed by the
; callers, unchecked, and again where only the comparison of the capacities
; implied the old capacity's bound.

; The counted nest calls the grower with element counts, and once it is
; inlined the limit is a constant: PTRDIFF_MAX / 8 for doubles.
; CHECK-LABEL: define internal void @diffecounted(
; CHECK: %[[next:.+]] = select i1 %{{.+}}, i64 %{{.+}}, i64 %v_groupcapacity.0
; CHECK-NEXT: %[[oldlarge:.+]] = icmp ugt i64 %v_groupcapacity.0, 1152921504606846975
; CHECK-NEXT: br i1 %[[oldlarge]], label %failed.i, label %compare.i
; CHECK: compare.i:
; CHECK-NEXT: %[[more:.+]] = icmp ugt i64 %[[next]], %v_groupcapacity.0
; CHECK-NEXT: br i1 %[[more]], label %check.i, label %__enzyme_grow_ragged_cache_double.exit
; CHECK: check.i:
; CHECK-NEXT: %[[large:.+]] = icmp ugt i64 %[[next]], 1152921504606846975
; CHECK-NEXT: br i1 %[[large]], label %failed.i, label %grow.i
; CHECK: grow.i:
; CHECK-NEXT: %[[old:.+]] = mul nuw nsw i64 %v_groupcapacity.0, 8
; CHECK-NEXT: %[[new:.+]] = mul nuw nsw i64 %[[next]], 8
; CHECK-NEXT: %[[buffer:.+]] = call noalias ptr @malloc(i64 %[[new]])
; CHECK-NEXT: %[[null:.+]] = icmp eq ptr %[[buffer]], null
; CHECK-NEXT: br i1 %[[null]], label %failed.i, label %allocated.i
; CHECK: allocated.i:
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 1 %[[buffer]], ptr align 1 %{{.+}}, i64 %[[old]], i1 false)
; CHECK: failed.i:
; CHECK-NEXT: call void @llvm.trap()
; CHECK-NEXT: unreachable

; The grower itself: bound the old capacity, compare the capacities, bound the
; new one, then form the byte counts, allocate and check the allocation.
; CHECK-LABEL: define internal ptr @__enzyme_grow_ragged_cache_double(ptr %0, i64 %1, i64 %2, i64 %3)
; CHECK-NEXT: entry:
; CHECK-NEXT: %[[limit:.+]] = udiv i64 9223372036854775807, %3
; CHECK-NEXT: %[[goldlarge:.+]] = icmp ugt i64 %1, %[[limit]]
; CHECK-NEXT: br i1 %[[goldlarge]], label %failed, label %compare
; CHECK: compare:
; CHECK-NEXT: %[[gmore:.+]] = icmp ugt i64 %2, %1
; CHECK-NEXT: br i1 %[[gmore]], label %check, label %done
; CHECK: check:
; CHECK-NEXT: %[[glarge:.+]] = icmp ugt i64 %2, %[[limit]]
; CHECK-NEXT: br i1 %[[glarge]], label %failed, label %grow
; CHECK: grow:
; CHECK-NEXT: %[[gold:.+]] = mul nuw nsw i64 %1, %3
; CHECK-NEXT: %[[gnew:.+]] = mul nuw nsw i64 %2, %3
; CHECK-NEXT: %[[gbuffer:.+]] = call noalias ptr @malloc(i64 %[[gnew]])
; CHECK-NEXT: %[[gnull:.+]] = icmp eq ptr %[[gbuffer]], null
; CHECK-NEXT: br i1 %[[gnull]], label %failed, label %allocated
; CHECK: allocated:
; CHECK-NEXT: call void @llvm.memcpy.p0.p0.i64(ptr align 1 %[[gbuffer]], ptr align 1 %0, i64 %[[gold]], i1 false)
; CHECK-NEXT: call void @free(ptr %0)
; CHECK-NEXT: br label %done
; CHECK: failed:
; CHECK-NEXT: call void @llvm.trap()
; CHECK-NEXT: unreachable

; The dynamic nest's reserve helper passes the capacities in elements.
; CHECK-LABEL: define internal void @diffedynamic(
; CHECK: grow.i:
; CHECK: call ptr @__enzyme_grow_ragged_cache_double(ptr %v_groupbuffer.1, i64 %v_groupcapacity.1, i64 %{{.+}}, i64 8)

; With zeroed caches the grower clears the new elements, new minus old bytes.
; ZERO-LABEL: define internal ptr @__enzyme_grow_ragged_cache_zero_double(ptr %0, i64 %1, i64 %2, i64 %3)
; ZERO: grow:
; ZERO-NEXT: %[[zold:.+]] = mul nuw nsw i64 %1, %3
; ZERO-NEXT: %[[znew:.+]] = mul nuw nsw i64 %2, %3
; ZERO: allocated:
; ZERO: %[[start:.+]] = getelementptr inbounds i8, ptr %{{.+}}, i64 %[[zold]]
; ZERO-NEXT: %[[count:.+]] = sub i64 %[[znew]], %[[zold]]
; ZERO-NEXT: call void @llvm.memset.p0.i64(ptr align 1 %[[start]], i8 0, i64 %[[count]], i1 false)
; ZERO: failed:
; ZERO-NEXT: call void @llvm.trap()

declare void @__enzyme_autodiff(...)

; A counted inner loop: each event's chunk is reserved where its loop begins,
; and the grower is inlined there.
define double @counted(ptr noalias %x, ptr noalias readonly %lengths, i64 %n) {
entry:
  %has.events = icmp sgt i64 %n, 0
  br i1 %has.events, label %event, label %exit
event:
  %i = phi i64 [0, %entry], [%inext, %event.end]
  %s0 = phi double [0.0, %entry], [%s2, %event.end]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.rows = icmp sgt i64 %len, 0
  br i1 %has.rows, label %row, label %event.end
row:
  %j = phi i64 [0, %event], [%jnext, %row]
  %s = phi double [%s0, %event], [%snext, %row]
  %p = getelementptr double, ptr %x, i64 %j
  %v = load double, ptr %p
  %sq = fmul double %v, %v
  store double %sq, ptr %p
  %snext = fadd double %s, %sq
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %event.end, label %row
event.end:
  %s2 = phi double [%s0, %event], [%snext, %row]
  %inext = add nuw nsw i64 %i, 1
  %event.done = icmp eq i64 %inext, %n
  br i1 %event.done, label %exit, label %event
exit:
  %result = phi double [0.0, %entry], [%s2, %event.end]
  ret double %result
}

; An inner loop without a trip count: it reserves one more element per
; iteration, and the reserve helper calls the grower when the buffer is full.
define double @dynamic(ptr noalias %x, ptr noalias readonly %lengths, i64 %n, double %stop) {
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

define void @test_counted(ptr %x, ptr %dx, ptr %lengths, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @counted, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n)
  ret void
}

define void @test_dynamic(ptr %x, ptr %dx, ptr %lengths, i64 %n, double %stop) {
  call void (...) @__enzyme_autodiff(ptr @dynamic, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, i64 %n, metadata !"enzyme_const", double %stop)
  ret void
}

; 40 events of 1 to 3 rows grow the buffer past its first sixteen elements
; several times; every row squares x[0] (and x[1], x[2] where it reaches them).
@lengths = constant [40 x i64] [i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1,
                                i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3,
                                i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2,
                                i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1]
@x = global [3 x double] [double 1.0, double 1.0, double 1.0]
@dx = global [3 x double] zeroinitializer
@y = global [3 x double] [double 1.0, double 1.0, double 1.0]
@dy = global [3 x double] zeroinitializer

; Each row squares x[k] in place, so at x = 1 every square is 1 and the m-th
; row that reaches x[k] adds x^(2^m), whose derivative is 2^m: x[k] reached by
; r rows gets 2^(r+1) - 2. All 40 rows reach x[0], 26 reach x[1] and 13 reach
; x[2]. With %stop = 2 no row ends early.
define i32 @main() {
  call void @test_counted(ptr @x, ptr @dx, ptr @lengths, i64 40)
  call void @test_dynamic(ptr @y, ptr @dy, ptr @lengths, i64 40, double 2.0)
  %a0 = load double, ptr @dx
  %pa1 = getelementptr double, ptr @dx, i64 1
  %a1 = load double, ptr %pa1
  %pa2 = getelementptr double, ptr @dx, i64 2
  %a2 = load double, ptr %pa2
  %b0 = load double, ptr @dy
  %pb1 = getelementptr double, ptr @dy, i64 1
  %b1 = load double, ptr %pb1
  %pb2 = getelementptr double, ptr @dy, i64 2
  %b2 = load double, ptr %pb2
  %ok0 = fcmp oeq double %a0, 2.199023255550e+12
  %ok1 = fcmp oeq double %a1, 1.34217726e+08
  %ok2 = fcmp oeq double %a2, 1.6382e+04
  %ok3 = fcmp oeq double %b0, 2.199023255550e+12
  %ok4 = fcmp oeq double %b1, 1.34217726e+08
  %ok5 = fcmp oeq double %b2, 1.6382e+04
  %c0 = and i1 %ok0, %ok1
  %c1 = and i1 %c0, %ok2
  %c2 = and i1 %c1, %ok3
  %c3 = and i1 %c2, %ok4
  %all = and i1 %c3, %ok5
  %wrong = xor i1 %all, true
  %status = zext i1 %wrong to i32
  ret i32 %status
}
