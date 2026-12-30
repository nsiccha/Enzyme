; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi
;
; The record layout is chosen at runtime. The first pass copies 7 into
; the numeric field. If the destination is its own shadow, the second
; pass must leave the 7 there and read a zero tangent through the phi.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"
%Number = type { i64, double }
%Pointer = type { i64, ptr }
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1 immarg)
declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_fwdsplit(ptr, ...)

define internal void @copy(ptr noalias %dst, ptr noalias readonly %src, i64 %n, i64 %k, i1 %numeric, ptr noalias %out) noinline {
entry:
  %id = load i64, ptr %src
  %skip = icmp eq i64 %id, -7
  br i1 %skip, label %done, label %move
move:
  %bytes = shl nsw i64 %n, 4
  call void @llvm.memcpy.p0.p0.i64(ptr %dst, ptr %src, i64 %bytes, i1 false)
  br i1 %numeric, label %number, label %pointer
number:
  %slot = getelementptr inbounds %Number, ptr %dst, i64 %k, i32 1
  br label %read
pointer:
  %other = getelementptr inbounds %Pointer, ptr %dst, i64 %k, i32 1
  %address = load ptr, ptr %other
  br label %read
read:
  %p = phi ptr [ %slot, %number ], [ %address, %pointer ]
  %x = load double, ptr %p
  %y = fmul double %x, 3.0
  store double %y, ptr %out
  br label %done
done:
  ret void
}

define i32 @main() {
  %dst = alloca [3 x %Number]
  %src = alloca [3 x %Number]
  %o = alloca double
  %d = alloca double
  store [3 x %Number] zeroinitializer, ptr %src
  %field = getelementptr %Number, ptr %src, i64 1, i32 1
  store double 7.0, ptr %field
  store double 1.0, ptr %d
  %tn = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @copy, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %dst, metadata !"enzyme_const", ptr %src, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", i64 1, metadata !"enzyme_const", i1 true, metadata !"enzyme_dup", ptr %o, ptr %d)
  call void (ptr, ...) @__enzyme_fwdsplit(ptr @copy, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %dst, ptr %dst, metadata !"enzyme_const", ptr %src, metadata !"enzyme_const", i64 3, metadata !"enzyme_const", i64 1, metadata !"enzyme_const", i1 true, metadata !"enzyme_dup", ptr %o, ptr %d, ptr %tn)
  %valptr = getelementptr %Number, ptr %dst, i64 1, i32 1
  %val = load double, ptr %valptr
  %bad = fcmp une double %val, 7.0
  %nval = load double, ptr %d
  %nbad = fcmp une double %nval, 0.0
  %status = select i1 %nbad, i32 2, i32 0
  %result = select i1 %bad, i32 1, i32 %status
  ret i32 %result
}
