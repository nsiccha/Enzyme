; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=true -passes="enzyme,verify" -S | %lli - ; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=true -enzyme-coalesce-tape=false -passes="enzyme,verify" -S | %lli - ; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-caller-owned-tapes=true -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; Two mutually exclusive branches each cache a double before a loop has its
; caches put on the tape, so that the doubles share a slot and the slots after
; it move up by one. What the augmented pass notes about the slot of a loop
; cache must move with it: whether the caller owns its memory (@gather), and
; which field of which packed group it is (@ragged). Otherwise the reverse pass
; of @gather frees memory of its caller, and that of @ragged reads each cache as
; the one before it.

; The tape holds the double, then the indices, in memory of the caller.
; CHECK-LABEL: define internal { double, ptr } @augmented_gather(
; CHECK-NOT: call {{.*}}@malloc(
; CHECK: call {{.*}}@__enzyme_caller_tape_reserve(
; CHECK-NOT: call {{.*}}@malloc(
; CHECK: }
; CHECK-LABEL: define internal {{.*}}@diffegather(
; CHECK-NOT: call void @free(
; CHECK: }

target triple = "x86_64-unknown-linux-gnu"

declare void @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)

; p = c ? p * p : p * p * p, and the sum of the elements of x at the indices,
; which are overwritten.
define double @gather(ptr noalias %p, ptr noalias %x, ptr noalias %indices, i64 %n, i1 %c) noinline nounwind {
entry:
  br i1 %c, label %square, label %cube
square:
  %a = load double, ptr %p
  %aa = fmul double %a, %a
  store double %aa, ptr %p
  br label %loop
cube:
  %b = load double, ptr %p
  %bb = fmul double %b, %b
  %bbb = fmul double %bb, %b
  store double %bbb, ptr %p
  br label %loop
loop:
  %i = phi i64 [ 0, %square ], [ 0, %cube ], [ %next, %loop ]
  %sum = phi double [ 0.0, %square ], [ 0.0, %cube ], [ %acc, %loop ]
  %ip = getelementptr i32, ptr %indices, i64 %i
  %ix = load i32, ptr %ip
  %xp = getelementptr double, ptr %x, i32 %ix
  %v = load double, ptr %xp
  %acc = fadd double %v, %sum
  store i32 0, ptr %ip
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %n
  br i1 %more, label %loop, label %exit
exit:
  ret double %acc
}

define double @caller(ptr noalias %p, ptr noalias %x, ptr noalias %indices, i64 %n, i64 %calls) {
entry:
  br label %loop
loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %acc, %loop ]
  %offset = mul i64 %i, %n
  %slice = getelementptr i32, ptr %indices, i64 %offset
  %odd = trunc i64 %i to i1
  %v = call double @gather(ptr %p, ptr %x, ptr %slice, i64 %n, i1 %odd)
  %acc = fadd double %sum, %v
  %next = add nuw i64 %i, 1
  %more = icmp ult i64 %next, %calls
  br i1 %more, label %loop, label %exit
exit:
  ret double %acc
}

; p = c ? p * p : p * p * p, then x = y = x * y in rows of different lengths,
; whose old values are two fields of one packed cache group.
define double @ragged(ptr noalias %p, ptr noalias %x, ptr noalias %y, ptr noalias readonly %lengths, i64 %n, i1 %c) {
entry:
  br i1 %c, label %square, label %cube
square:
  %a = load double, ptr %p
  %aa = fmul double %a, %a
  store double %aa, ptr %p
  br label %event
cube:
  %b = load double, ptr %p
  %bb = fmul double %b, %b
  %bbb = fmul double %bb, %b
  store double %bbb, ptr %p
  br label %event
event:
  %i = phi i64 [ 0, %square ], [ 0, %cube ], [ %inext, %event.end ]
  %s0 = phi double [ 0.0, %square ], [ 0.0, %cube ], [ %s2, %event.end ]
  %lenptr = getelementptr i64, ptr %lengths, i64 %i
  %len = load i64, ptr %lenptr
  %has.rows = icmp sgt i64 %len, 0
  br i1 %has.rows, label %row, label %event.end
row:
  %j = phi i64 [ 0, %event ], [ %jnext, %row ]
  %s = phi double [ %s0, %event ], [ %snext, %row ]
  %px = getelementptr double, ptr %x, i64 %j
  %py = getelementptr double, ptr %y, i64 %j
  %v = load double, ptr %px
  %w = load double, ptr %py
  %vw = fmul double %v, %w
  store double %vw, ptr %px
  store double %vw, ptr %py
  %snext = fadd double %s, %vw
  %jnext = add nuw nsw i64 %j, 1
  %row.done = icmp eq i64 %jnext, %len
  br i1 %row.done, label %event.end, label %row
event.end:
  %s2 = phi double [ %s0, %event ], [ %snext, %row ]
  %inext = add nuw nsw i64 %i, 1
  %event.done = icmp eq i64 %inext, %n
  br i1 %event.done, label %exit, label %event
exit:
  ret double %s2
}

@indices = global [9 x i32] [i32 0, i32 2, i32 1, i32 2, i32 2, i32 3, i32 0, i32 1, i32 3]
@lengths = constant [4 x i64] [i64 2, i64 0, i64 1, i64 2]
@p = global double 1.0
@dp = global double 1.0
@x = global [4 x double] zeroinitializer
@dx = global [4 x double] zeroinitializer
@y = global [4 x double] zeroinitializer
@dy = global [4 x double] zeroinitializer

; Whether the shadows of p, x and y are the given values.
define i1 @expect(double %ep, double %x0, double %x1, double %x2, double %x3, double %y0, double %y1) {
  %gp = load double, ptr @dp
  %gx0 = load double, ptr @dx
  %gx1 = load double, ptr getelementptr (double, ptr @dx, i64 1)
  %gx2 = load double, ptr getelementptr (double, ptr @dx, i64 2)
  %gx3 = load double, ptr getelementptr (double, ptr @dx, i64 3)
  %gy0 = load double, ptr @dy
  %gy1 = load double, ptr getelementptr (double, ptr @dy, i64 1)
  %okp = fcmp oeq double %gp, %ep
  %ok0 = fcmp oeq double %gx0, %x0
  %ok1 = fcmp oeq double %gx1, %x1
  %ok2 = fcmp oeq double %gx2, %x2
  %ok3 = fcmp oeq double %gx3, %x3
  %ok4 = fcmp oeq double %gy0, %y0
  %ok5 = fcmp oeq double %gy1, %y1
  %and0 = and i1 %okp, %ok0
  %and1 = and i1 %and0, %ok1
  %and2 = and i1 %and1, %ok2
  %and3 = and i1 %and2, %ok3
  %and4 = and i1 %and3, %ok4
  %and5 = and i1 %and4, %ok5
  ret i1 %and5
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; The gradient of the sum @ragged returns, plus p, at p = 2, x = (2, 3) and
; y = (5, 7).
define void @split(i1 %c) {
  store double 2.0, ptr @p
  store double 1.0, ptr @dp
  store double 2.0, ptr @x
  store double 3.0, ptr getelementptr (double, ptr @x, i64 1)
  store double 5.0, ptr @y
  store double 7.0, ptr getelementptr (double, ptr @y, i64 1)
  call void @llvm.memset.p0.i64(ptr @dx, i8 0, i64 32, i1 false)
  call void @llvm.memset.p0.i64(ptr @dy, i8 0, i64 32, i1 false)
  %aug = call { ptr, double } (ptr, ...) @__enzyme_augmentfwd(ptr @ragged, metadata !"enzyme_dup", ptr @p, ptr @dp, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @y, ptr @dy, metadata !"enzyme_const", ptr @lengths, i64 4, i1 %c)
  %tape = extractvalue { ptr, double } %aug, 0
  call void (ptr, ...) @__enzyme_reverse(ptr @ragged, metadata !"enzyme_dup", ptr @p, ptr @dp, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @y, ptr @dy, metadata !"enzyme_const", ptr @lengths, i64 4, i1 %c, double 1.0, ptr %tape)
  ret void
}

; Element 0 is in three rows and element 1 in two. With z = x * y, they add
; z + z^2 + z^4 and z + z^2 to the sum, whose derivatives by z are
; 1 + 2z + 4z^3 = 4021 at z = 10 and 1 + 2z = 43 at z = 21.
define i32 @main() {
  call void (...) @__enzyme_autodiff(ptr @caller, metadata !"enzyme_dup", ptr @p, ptr @dp, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_const", ptr @indices, i64 3, i64 3)
  %ok.gather = call i1 @expect(double 18.0, double 2.0, double 2.0, double 3.0, double 2.0, double 0.0, double 0.0)
  br i1 %ok.gather, label %grouped, label %bad.gather
grouped:
  call void @split(i1 true)
  %ok.square = call i1 @expect(double 4.0, double 20105.0, double 301.0, double 0.0, double 0.0, double 8042.0, double 129.0)
  br i1 %ok.square, label %other, label %bad.square
other:
  call void @split(i1 false)
  %ok.cube = call i1 @expect(double 12.0, double 20105.0, double 301.0, double 0.0, double 0.0, double 8042.0, double 129.0)
  br i1 %ok.cube, label %good, label %bad.cube
good:
  ret i32 0
bad.gather:
  ret i32 1
bad.square:
  ret i32 2
bad.cube:
  ret i32 3
}
