; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=NOHINT
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -mtriple=nvptx64-nvidia-cuda -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=NOHINT
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-zero-cache=true -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=EXEC
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-packed-cache-size-hints=false -passes="enzyme,verify" -S | %lli - | FileCheck %s --check-prefix=OFF
; RUN: %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-zero-cache=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s --check-prefix=ZERO
;
; A packed ragged cache starts every call with empty buffers, which double as
; they fill, copying what they hold each time. A gradient called again and
; again repeats the same growth on every call. Each buffer therefore keeps, in
; a module global of its own, the most elements an earlier call stored in it.
; Where the forward pass enters the nest it allocates that many, and where the
; forward pass leaves the nest it raises the global to what this call stored.
; A later call that needs no more makes one allocation per buffer and copies
; nothing.
;
; This module counts its own allocations: the derivatives call the malloc
; defined below. Each test function differentiates a loop nest three times on
; the same data.

declare void @__enzyme_autodiff(...)
declare ptr @calloc(i64, i64)
declare i32 @printf(ptr, ...)

@allocations = global i64 0
@allocated.bytes = global i64 0

define ptr @malloc(i64 %bytes) {
entry:
  %count = load i64, ptr @allocations
  %count.next = add i64 %count, 1
  store i64 %count.next, ptr @allocations
  %total = load i64, ptr @allocated.bytes
  %total.next = add i64 %total, %bytes
  store i64 %total.next, ptr @allocated.bytes
  %memory = call ptr @calloc(i64 1, i64 %bytes)
  ret ptr %memory
}

; A counted inner loop of 1 to 3 rows per event: one packed buffer of the
; overwritten values, 80 of them over the 40 events.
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

; An inner loop with no trip count at its entry: it leaves at the end of the
; row, or as soon as a square exceeds %stop. It reserves one more element each
; time it begins an iteration, in a buffer whose address and capacity it keeps
; in stack slots; the remembered count starts those too. With %stop = 0.5
; every row leaves after its first element: 40 elements.
define double @dynamic(ptr noalias %x, ptr noalias readonly %lengths, i64 %n, double %stop) {
entry:
  %has.rows = icmp sgt i64 %n, 0
  br i1 %has.rows, label %row, label %exit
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
  %s2 = phi double [%s0, %row], [%snext, %cell], [%snext, %cell.next]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %exit, label %row
exit:
  %result = phi double [0.0, %entry], [%s2, %row.end]
  ret double %result
}

; An outer loop with no trip count at its entry: it stops before the first row
; that %stops flags, or after %n rows. Its rows are appended to a buffer of
; offsets like any other level (packed-dynamic-root.ll). The count of %n bounds
; the loop, so the nest reserves room for 32 rows, as many as fit in 256 bytes,
; where it is entered (-enzyme-reserve-dynamic-caches). With the flag at row 20
; the call stores 20 of them, but the remembered count is the reservation's
; 32, so that the next call does not grow there.
define double @stopped(ptr noalias %x, ptr noalias readonly %lengths, ptr noalias readonly %stops, i64 %n) {
entry:
  %has.rows = icmp sgt i64 %n, 0
  br i1 %has.rows, label %row, label %exit
row:
  %i = phi i64 [0, %entry], [%inext, %row.end]
  %s0 = phi double [0.0, %entry], [%s2, %row.end]
  %stopptr = getelementptr i8, ptr %stops, i64 %i
  %flag = load i8, ptr %stopptr
  %stop = icmp ne i8 %flag, 0
  br i1 %stop, label %exit, label %row.body
row.body:
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.cells = icmp sgt i64 %len, 0
  br i1 %has.cells, label %cell, label %row.end
cell:
  %j = phi i64 [0, %row.body], [%jnext, %cell]
  %s = phi double [%s0, %row.body], [%snext, %cell]
  %p = getelementptr double, ptr %x, i64 %j
  %v = load double, ptr %p
  %sq = fmul double %v, %v
  store double %sq, ptr %p
  %snext = fadd double %s, %sq
  %jnext = add nuw nsw i64 %j, 1
  %cells.done = icmp eq i64 %jnext, %len
  br i1 %cells.done, label %row.end, label %cell
row.end:
  %s2 = phi double [%s0, %row.body], [%snext, %cell]
  %inext = add nuw nsw i64 %i, 1
  %rows.done = icmp eq i64 %inext, %n
  br i1 %rows.done, label %exit, label %row
exit:
  %result = phi double [0.0, %entry], [%s0, %row], [%s2, %row.end]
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

define void @test_stopped(ptr %x, ptr %dx, ptr %lengths, ptr %stops, i64 %n) {
  call void (...) @__enzyme_autodiff(ptr @stopped, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %lengths, metadata !"enzyme_const", ptr %stops, i64 %n)
  ret void
}

@lengths = constant [40 x i64] [i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1,
                                i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3,
                                i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2,
                                i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 1, i64 3, i64 2, i64 3]
@stops = constant [40 x i8] [i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0,
                              i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0,
                              i8 1, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0,
                              i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0, i8 0]
@x = global [3 x double] [double 1.0, double 1.0, double 1.0]
@dx = global [3 x double] zeroinitializer

@counted.name = private unnamed_addr constant [8 x i8] c"counted\00"
@dynamic.name = private unnamed_addr constant [8 x i8] c"dynamic\00"
@stopped.name = private unnamed_addr constant [8 x i8] c"stopped\00"
@format = private unnamed_addr constant [44 x i8] c"%s call %d: %ld allocations, %ld bytes, %s\0A\00"
@right = private unnamed_addr constant [15 x i8] c"right gradient\00"
@wrong = private unnamed_addr constant [15 x i8] c"wrong gradient\00"

; Prints the allocations and bytes of one call and whether the gradient is
; the expected one. At x = 1 every square is 1 and x stays 1, so every call
; computes the same gradient: the m-th row that squares x[k] adds x^(2^m),
; whose derivative is 2^m, so x[k] squared by r rows gets 2^(r+1) - 2.
define void @report(ptr %name, i32 %call, i64 %count, i64 %bytes, double %e0, double %e1, double %e2) {
entry:
  %a0 = load double, ptr @dx
  %pa1 = getelementptr double, ptr @dx, i64 1
  %a1 = load double, ptr %pa1
  %pa2 = getelementptr double, ptr @dx, i64 2
  %a2 = load double, ptr %pa2
  %ok0 = fcmp oeq double %a0, %e0
  %ok1 = fcmp oeq double %a1, %e1
  %ok2 = fcmp oeq double %a2, %e2
  %c0 = and i1 %ok0, %ok1
  %ok = and i1 %c0, %ok2
  %verdict = select i1 %ok, ptr @right, ptr @wrong
  %unused = call i32 (ptr, ...) @printf(ptr @format, ptr %name, i32 %call, i64 %count, i64 %bytes, ptr %verdict)
  store [3 x double] zeroinitializer, ptr @dx
  ret void
}

define void @run_counted(i32 %call) {
entry:
  %count0 = load i64, ptr @allocations
  %bytes0 = load i64, ptr @allocated.bytes
  call void @test_counted(ptr @x, ptr @dx, ptr @lengths, i64 40)
  %count1 = load i64, ptr @allocations
  %bytes1 = load i64, ptr @allocated.bytes
  %count = sub i64 %count1, %count0
  %bytes = sub i64 %bytes1, %bytes0
  ; All 40 rows square x[0], 27 square x[1] and 14 square x[2].
  call void @report(ptr @counted.name, i32 %call, i64 %count, i64 %bytes, double 2.199023255550e+12, double 2.68435454e+08, double 3.2766e+04)
  ret void
}

define void @run_dynamic(i32 %call) {
entry:
  %count0 = load i64, ptr @allocations
  %bytes0 = load i64, ptr @allocated.bytes
  call void @test_dynamic(ptr @x, ptr @dx, ptr @lengths, i64 40, double 5.000000e-01)
  %count1 = load i64, ptr @allocations
  %bytes1 = load i64, ptr @allocated.bytes
  %count = sub i64 %count1, %count0
  %bytes = sub i64 %bytes1, %bytes0
  ; Every row squares x[0] once and leaves.
  call void @report(ptr @dynamic.name, i32 %call, i64 %count, i64 %bytes, double 2.199023255550e+12, double 0.0, double 0.0)
  ret void
}

define void @run_stopped(i32 %call) {
entry:
  %count0 = load i64, ptr @allocations
  %bytes0 = load i64, ptr @allocated.bytes
  call void @test_stopped(ptr @x, ptr @dx, ptr @lengths, ptr @stops, i64 40)
  %count1 = load i64, ptr @allocations
  %bytes1 = load i64, ptr @allocated.bytes
  %count = sub i64 %count1, %count0
  %bytes = sub i64 %bytes1, %bytes0
  ; The first 20 rows square x[0], 13 of them x[1] and 7 x[2].
  call void @report(ptr @stopped.name, i32 %call, i64 %count, i64 %bytes, double 2.097150e+06, double 1.6382e+04, double 2.54e+02)
  ret void
}

define i32 @main() {
entry:
  call void @run_counted(i32 1)
  call void @run_counted(i32 2)
  call void @run_counted(i32 3)
  call void @run_dynamic(i32 1)
  call void @run_dynamic(i32 2)
  call void @run_dynamic(i32 3)
  call void @run_stopped(i32 1)
  call void @run_stopped(i32 2)
  call void @run_stopped(i32 3)
  ret i32 0
}

; One global per buffer, internal, zero at load and inactive. The names come
; from the cache's and are made unique in the order the caches are created.
; CHECK: @v_groupsizehint0 = internal global i64 0, align 8, !enzyme_inactive ![[INACTIVE:[0-9]+]]
; CHECK-NEXT: @v_groupsizehint0.1 = internal global i64 0, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK-NEXT: @v_groupsizehint1 = internal global i64 0, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK-NEXT: @v_groupsizehint0.2 = internal global i64 0, align 8, !enzyme_inactive ![[INACTIVE]]

; Where the counted nest is entered, the buffer is grown from nothing to the
; remembered count (by the inlined grower, which allocates nothing for zero),
; and its capacity starts there. Where the nest is left, the count this call
; used replaces the remembered one if it is larger.
; CHECK-LABEL: define internal void @diffecounted(
; CHECK: event.preheader:
; CHECK: %malloccall = tail call noalias nonnull ptr @malloc(i64 %mallocsize)
; CHECK: %[[HINT:.+]] = load atomic i64, ptr @v_groupsizehint0 monotonic, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK-NEXT: %[[ANY:.+]] = icmp ugt i64 %[[HINT]], 0
; CHECK-NEXT: br i1 %[[ANY]], label %check.i, label %__enzyme_grow_ragged_cache_double.exit
; CHECK: __enzyme_grow_ragged_cache_double.exit:
; CHECK-NEXT: %[[START:.+]] = phi ptr [ null, %event.preheader ], [ %{{.+}}, %allocated.i ]
; CHECK-NEXT: store ptr %[[START]], ptr %malloccall, align 8
; CHECK: event:
; CHECK-DAG: %v_groupbuffer.0 = phi ptr [ %[[START]], %__enzyme_grow_ragged_cache_double.exit ], [ %v_groupbuffer.1, %event.end ]
; CHECK-DAG: %v_groupcapacity.0 = phi i64 [ %[[HINT]], %__enzyme_grow_ragged_cache_double.exit ], [ %v_groupcapacity.1, %event.end ]
; CHECK: exit.loopexit:
; CHECK-NEXT: %[[OLD:.+]] = load atomic i64, ptr @v_groupsizehint0 monotonic, align 8
; CHECK-NEXT: %[[MORE:.+]] = icmp ugt i64 %v_groupused.1, %[[OLD]]
; CHECK-NEXT: br i1 %[[MORE]], label %record.i, label %invertexit
; CHECK: record.i:
; CHECK-NEXT: store atomic i64 %v_groupused.1, ptr @v_groupsizehint0 monotonic, align 8
; CHECK-NEXT: br label %invertexit

; With zeroed caches the start is still allocated without zeroing: the buffer
; holds numbers and no pass reads past what its call stored. Zeroing it would
; let LLVM fold the inlined grower's malloc and memset of an empty old buffer
; into a calloc, which a frontend's pool of large caches does not take. Growth
; inside the nest still zeroes what it adds.
; ZERO-LABEL: define internal void @diffecounted(
; ZERO: load atomic i64, ptr @v_groupsizehint0 monotonic
; ZERO-NOT: @llvm.memset
; ZERO: __enzyme_grow_ragged_cache_double.exit:
; ZERO: call void @llvm.memset
; ZERO: __enzyme_grow_ragged_cache_zero_double.exit:

; The recorder writes only a larger count, so that calls that need no more
; leave the global's cache line alone.
; CHECK: define internal void @__enzyme_record_ragged_cache_size(ptr %0, i64 %1) #[[RECORDER:[0-9]+]] {
; CHECK-NEXT: entry:
; CHECK-NEXT: %2 = load atomic i64, ptr %0 monotonic, align 8
; CHECK-NEXT: %3 = icmp ugt i64 %1, %2
; CHECK-NEXT: br i1 %3, label %record, label %done
; CHECK: record:
; CHECK-NEXT: store atomic i64 %1, ptr %0 monotonic, align 8

; A dynamic chunk keeps its buffer and capacity in stack slots: both start
; from the remembered count.
; CHECK-LABEL: define internal void @diffedynamic(
; CHECK: %[[DHINT:.+]] = load atomic i64, ptr @v_groupsizehint0.1 monotonic, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK: __enzyme_grow_ragged_cache_double.exit:
; CHECK-NEXT: %[[DSTART:.+]] = phi ptr [ null, %row.preheader ], [ %{{.+}}, %allocated.i ]
; CHECK: row:
; CHECK-NEXT: %v_groupbuffer.0 = phi ptr [ %[[DSTART]], %__enzyme_grow_ragged_cache_double.exit ], [ %v_groupbuffer.3, %row.end ]
; CHECK-NEXT: %v_groupcapacity.0 = phi i64 [ %[[DHINT]], %__enzyme_grow_ragged_cache_double.exit ], [ %v_groupcapacity.3, %row.end ]
; CHECK: exit.loopexit:
; CHECK: store atomic i64 %v_groupused.1, ptr @v_groupsizehint0.1 monotonic, align 8

; The rows of a dynamic outermost loop: the buffer starts from the remembered
; count before the loop's entry reservation, which grows it only past that.
; Where the nest is left, the count remembered is the larger of the rows
; begun and the reservation.
; CHECK-LABEL: define internal void @diffestopped(
; CHECK: %[[ROWS:.+]] = load atomic i64, ptr @v_groupsizehint1 monotonic, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK: %[[LAST:.+]] = call i64 @llvm.umin.i64(i64 %{{.+}}, i64 32)
; CHECK-NEXT: %[[AFTER:.+]] = add nuw i64 %[[LAST]], 1
; CHECK-NEXT: %[[RESERVED:.+]] = call i64 @llvm.umin.i64(i64 %[[AFTER]], i64 32)
; CHECK-NEXT: %[[GROW:.+]] = icmp ugt i64 %[[RESERVED]], %[[ROWS]]
; CHECK-NEXT: br i1 %[[GROW]], label %grow.i{{[0-9]+}}, label %__enzyme_reserve_ragged_cache.exit
; CHECK: load atomic i64, ptr @v_groupsizehint0.2 monotonic, align 8, !enzyme_inactive ![[INACTIVE]]
; CHECK: exit.loopexit:
; CHECK: %[[PEAK:.+]] = call i64 @llvm.umax.i64(i64 %iv.next, i64 %[[RESERVED]])
; CHECK-NEXT: load atomic i64, ptr @v_groupsizehint1 monotonic, align 8
; CHECK: store atomic i64 %[[PEAK]], ptr @v_groupsizehint1 monotonic, align 8
; CHECK: store atomic i64 %v_groupused3.2, ptr @v_groupsizehint0.2 monotonic, align 8

; CHECK: attributes #[[RECORDER]] = { alwaysinline nounwind "enzyme_inactive" }
; CHECK: ![[INACTIVE]] = !{}

; NOHINT-NOT: sizehint
; NOHINT-NOT: record_ragged_cache_size

; From the second call on, each buffer is allocated once, at its final size.
; EXEC: counted call 1: 8 allocations, 2352 bytes, right gradient
; EXEC-NEXT: counted call 2: 2 allocations, 976 bytes, right gradient
; EXEC-NEXT: counted call 3: 2 allocations, 976 bytes, right gradient
; EXEC-NEXT: dynamic call 1: 5 allocations, 1544 bytes, right gradient
; EXEC-NEXT: dynamic call 2: 3 allocations, 968 bytes, right gradient
; EXEC-NEXT: dynamic call 3: 3 allocations, 968 bytes, right gradient
; EXEC-NEXT: stopped call 1: 8 allocations, 1280 bytes, right gradient
; EXEC-NEXT: stopped call 2: 3 allocations, 600 bytes, right gradient
; EXEC-NEXT: stopped call 3: 3 allocations, 600 bytes, right gradient

; Without the hints every call grows its buffers as the first does.
; OFF: counted call 1: 8 allocations, 2352 bytes, right gradient
; OFF-NEXT: counted call 2: 8 allocations, 2352 bytes, right gradient
; OFF-NEXT: counted call 3: 8 allocations, 2352 bytes, right gradient
; OFF-NEXT: dynamic call 1: 5 allocations, 1544 bytes, right gradient
; OFF-NEXT: dynamic call 2: 5 allocations, 1544 bytes, right gradient
; OFF-NEXT: dynamic call 3: 5 allocations, 1544 bytes, right gradient
; OFF-NEXT: stopped call 1: 8 allocations, 1280 bytes, right gradient
; OFF-NEXT: stopped call 2: 8 allocations, 1280 bytes, right gradient
; OFF-NEXT: stopped call 3: 8 allocations, 1280 bytes, right gradient
