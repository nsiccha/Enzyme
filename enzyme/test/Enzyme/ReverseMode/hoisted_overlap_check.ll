; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli -; fi

; Each column of a matrix is copied into storage of its own, then read. This is
; the shape that clang's loop vectorizer gives such a loop: a check at run time
; whether the column and its copy overlap picks between two versions of the
; copy, and the part of the check that does not change, `offset - x`, is hoisted
; out of the loop over the columns. Only the check uses the addresses, so the
; derivative of the sum of (j + 1) * x[i]^2 over both columns j is 6 * x[i].
; main returns 0 if the gradient at (1, 2, 3) is (6, 12, 18).

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

define double @columns(ptr %x, ptr %storage, i64 %offset) {
entry:
  %from = ptrtoint ptr %x to i64
  %reversed = sub i64 %offset, %from
  br label %column

column:
  %j = phi i64 [ 0, %entry ], [ %j.next, %column.end ]
  %total = phi double [ 0.0, %entry ], [ %sum.next, %column.end ]
  %begin = mul nuw nsw i64 %j, 3
  %copy = getelementptr inbounds double, ptr %storage, i64 %begin
  %to = ptrtoint ptr %copy to i64
  %distance = add i64 %reversed, %to
  %close = icmp ult i64 %distance, 32
  br i1 %close, label %elementwise, label %block

block:
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %copy, ptr align 8 %x, i64 24, i1 false)
  br label %read

elementwise:
  %k = phi i64 [ 0, %column ], [ %k.next, %elementwise ]
  %source = getelementptr inbounds double, ptr %x, i64 %k
  %value = load double, ptr %source, align 8
  %target = getelementptr inbounds double, ptr %copy, i64 %k
  store double %value, ptr %target, align 8
  %k.next = add nuw nsw i64 %k, 1
  %copied = icmp eq i64 %k.next, 3
  br i1 %copied, label %read, label %elementwise

read:
  %i = phi i64 [ 0, %block ], [ 0, %elementwise ], [ %i.next, %read ]
  %sum = phi double [ %total, %block ], [ %total, %elementwise ], [ %sum.next, %read ]
  %element = getelementptr inbounds double, ptr %copy, i64 %i
  %v = load double, ptr %element, align 8
  %square = fmul double %v, %v
  %j.1 = add nuw nsw i64 %j, 1
  %weight = sitofp i64 %j.1 to double
  %term = fmul double %square, %weight
  %sum.next = fadd double %sum, %term
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, 3
  br i1 %done, label %column.end, label %read

column.end:
  %j.next = add nuw nsw i64 %j, 1
  %last = icmp eq i64 %j.next, 2
  br i1 %last, label %exit, label %column

exit:
  ret double %sum.next
}

; offset 0 takes the block copy. The offset x - storage + 8 makes the distance
; of the first column 8, which takes the elementwise copy.
define i1 @check(i1 %overlap) {
entry:
  %x = alloca [3 x double], align 8
  %dx = alloca [3 x double], align 8
  %storage = alloca [6 x double], align 8
  %dstorage = alloca [6 x double], align 8
  store [3 x double] [double 1.0, double 2.0, double 3.0], ptr %x, align 8
  store [3 x double] zeroinitializer, ptr %dx, align 8
  store [6 x double] zeroinitializer, ptr %storage, align 8
  store [6 x double] zeroinitializer, ptr %dstorage, align 8
  %xi = ptrtoint ptr %x to i64
  %si = ptrtoint ptr %storage to i64
  %apart = sub i64 %xi, %si
  %near = add i64 %apart, 8
  %offset = select i1 %overlap, i64 %near, i64 0
  %r = call double (...) @__enzyme_autodiff(ptr @columns, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %storage, ptr %dstorage, metadata !"enzyme_const", i64 %offset)
  %d0 = load double, ptr %dx, align 8
  %p1 = getelementptr inbounds double, ptr %dx, i64 1
  %d1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %dx, i64 2
  %d2 = load double, ptr %p2, align 8
  %ok0 = fcmp oeq double %d0, 6.0
  %ok1 = fcmp oeq double %d1, 12.0
  %ok2 = fcmp oeq double %d2, 18.0
  %ok01 = and i1 %ok0, %ok1
  %ok = and i1 %ok01, %ok2
  ret i1 %ok
}

define i32 @main() {
entry:
  %apart = call i1 @check(i1 false)
  %near = call i1 @check(i1 true)
  %both = and i1 %apart, %near
  %status = select i1 %both, i32 0, i32 1
  ret i32 %status
}

declare double @__enzyme_autodiff(...)
declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg)
