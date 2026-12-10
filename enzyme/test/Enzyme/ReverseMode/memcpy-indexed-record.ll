; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A record copied between two run-time indices of an in-place array
; (`rec data[8]; size_t n;`, `data[n] = data[n - 1]; n++`) is one 24-byte
; memcpy. Type analysis knows the records' fields where the program reads
; them, at the loop's first index 0, but nothing at n or n - 1, so the
; reverse pass stopped with "Cannot deduce type of copy". Both indices step
; by the record's size, 24 bytes, so the copy is a whole record of the
; layout type analysis knows: an integer and two pointers.
; @factorize appends { f, null, null } with three stores, and @dup_last
; repeats the last record. @model scales c = x by 1 + *tw for each record
; and returns sum(c^2), so the gradient is 2 x prod(1 + 1/f)^2; with n = 6
; the factors are 2, 3, 6 and 6 again.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%rec = type { i64, ptr, ptr }
%plan = type { i64, ptr, [8 x %rec], i64 }

@.str = private unnamed_addr constant [21 x i8] c"dx %.4f expect %.4f\0A\00", align 1

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define void @factorize(ptr %p) noinline {
entry:
  %len = load i64, ptr %p, align 8, !tbaa !12
  %np = getelementptr inbounds i8, ptr %p, i64 208
  %data = getelementptr inbounds i8, ptr %p, i64 16
  br label %loop

loop:
  %f = phi i64 [ 2, %entry ], [ %f.next, %latch ]
  %r = urem i64 %len, %f
  %isf = icmp eq i64 %r, 0
  br i1 %isf, label %push, label %latch

push:
  %n = load i64, ptr %np, align 8, !tbaa !12
  %n1 = add i64 %n, 1
  store i64 %n1, ptr %np, align 8, !tbaa !12
  %slot = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %n
  store i64 %f, ptr %slot, align 8, !tbaa !15
  %s8 = getelementptr inbounds i8, ptr %slot, i64 8
  store ptr null, ptr %s8, align 8, !tbaa !14
  %s16 = getelementptr inbounds i8, ptr %slot, i64 16
  store ptr null, ptr %s16, align 8, !tbaa !16
  br label %latch

latch:
  %f.next = add nuw i64 %f, 1
  %more = icmp ule i64 %f.next, %len
  br i1 %more, label %loop, label %exit

exit:
  ret void
}

define void @dup_last(ptr %p) noinline {
entry:
  %np = getelementptr inbounds i8, ptr %p, i64 208
  %data = getelementptr inbounds i8, ptr %p, i64 16
  %n = load i64, ptr %np, align 8, !tbaa !12
  %last = add i64 %n, -1
  %src = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %last
  %dst = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %n
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %dst, ptr align 8 %src, i64 24, i1 false)
  %n1 = add i64 %n, 1
  store i64 %n1, ptr %np, align 8, !tbaa !12
  ret void
}

define double @model(ptr %x, i64 %n) {
entry:
  %p = alloca %plan, align 8
  store i64 %n, ptr %p, align 8, !tbaa !12
  %np = getelementptr inbounds i8, ptr %p, i64 208
  store i64 0, ptr %np, align 8, !tbaa !12
  call void @factorize(ptr %p)
  %cnt = load i64, ptr %np, align 8, !tbaa !12
  %mbytes = shl i64 %cnt, 3
  %mem = call noalias ptr @malloc(i64 %mbytes)
  %pmem = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %mem, ptr %pmem, align 8, !tbaa !5
  %data = getelementptr inbounds i8, ptr %p, i64 16
  br label %tw

tw:
  %k = phi i64 [ 0, %entry ], [ %k.next, %tw ]
  %fk.p = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %k, i32 0
  %tw.p = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %k, i32 1
  %tws.p = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %k, i32 2
  %mk = getelementptr inbounds double, ptr %mem, i64 %k
  store ptr %mk, ptr %tw.p, align 8, !tbaa !14
  store ptr %mk, ptr %tws.p, align 8, !tbaa !16
  %fk = load i64, ptr %fk.p, align 8, !tbaa !15
  %fd = uitofp i64 %fk to double
  %inv = fdiv double 1.000000e+00, %fd
  store double %inv, ptr %mk, align 8, !tbaa !17
  %k.next = add nuw i64 %k, 1
  %twdone = icmp eq i64 %k.next, %cnt
  br i1 %twdone, label %copy, label %tw

copy:
  call void @dup_last(ptr %p)
  %cnt2 = load i64, ptr %np, align 8, !tbaa !12
  %bytes = shl i64 %n, 3
  %c = call noalias ptr @malloc(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %c, ptr align 8 %x, i64 %bytes, i1 false)
  br label %recs

recs:
  %j = phi i64 [ 0, %copy ], [ %j.next, %scaled ]
  %tw.j = getelementptr inbounds [8 x %rec], ptr %data, i64 0, i64 %j, i32 1
  %twv = load ptr, ptr %tw.j, align 8, !tbaa !14
  %t = load double, ptr %twv, align 8, !tbaa !17
  %s = fadd double %t, 1.000000e+00
  br label %scale

scale:
  %i = phi i64 [ 0, %recs ], [ %i.next, %scale ]
  %ci = getelementptr inbounds double, ptr %c, i64 %i
  %cv = load double, ptr %ci, align 8, !tbaa !17
  %cs = fmul double %cv, %s
  store double %cs, ptr %ci, align 8, !tbaa !17
  %i.next = add nuw i64 %i, 1
  %sdone = icmp eq i64 %i.next, %n
  br i1 %sdone, label %scaled, label %scale

scaled:
  %j.next = add nuw i64 %j, 1
  %rdone = icmp eq i64 %j.next, %cnt2
  br i1 %rdone, label %sum, label %recs

sum:
  %q = phi i64 [ 0, %scaled ], [ %q.next, %sum ]
  %acc = phi double [ 0.000000e+00, %scaled ], [ %acc.next, %sum ]
  %cq = getelementptr inbounds double, ptr %c, i64 %q
  %cqv = load double, ptr %cq, align 8, !tbaa !17
  %v2 = fmul double %cqv, %cqv
  %acc.next = fadd double %acc, %v2
  %q.next = add nuw i64 %q, 1
  %done = icmp eq i64 %q.next, %n
  br i1 %done, label %out, label %sum

out:
  call void @free(ptr %c)
  ret double %acc.next
}

define i32 @main() {
entry:
  %x = alloca [6 x double], align 8
  %dx = alloca [6 x double], align 8
  store [6 x double] [double 5.000000e-01, double -1.000000e+00, double 2.000000e+00, double 2.500000e-01, double 1.500000e+00, double -7.500000e-01], ptr %x, align 8
  call void @llvm.memset.p0.i64(ptr %dx, i8 0, i64 48, i1 false)
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @model, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", i64 6)
  br label %print

print:
  %j = phi i64 [ 0, %entry ], [ %j.next, %print ]
  %xj.p = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %xj.p, align 8
  %dj.p = getelementptr inbounds double, ptr %dx, i64 %j
  %dj = load double, ptr %dj.p, align 8
  ; 2 x (3/2 * 4/3 * 7/6 * 7/6)^2 = 2401 x / 162
  %xe = fmul double %xj, 2.401000e+03
  %expect = fdiv double %xe, 1.620000e+02
  %pr = call i32 (ptr, ...) @printf(ptr @.str, double %dj, double %expect)
  %j.next = add nuw i64 %j, 1
  %pdone = icmp eq i64 %j.next, 6
  br i1 %pdone, label %end, label %print

end:
  ret i32 0
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"any pointer", !1, i64 0}
!3 = !{!"long", !1, i64 0}
!4 = !{!"double", !1, i64 0}
!5 = !{!13, !13, i64 0}
!8 = !{!"_ZTS3rec", !3, i64 0, !13, i64 8, !13, i64 16}
!12 = !{!3, !3, i64 0}
!13 = !{!"p1 double", !2, i64 0}
!14 = !{!8, !13, i64 8}
!15 = !{!8, !3, i64 0}
!16 = !{!8, !13, i64 16}
!17 = !{!4, !4, i64 0}

; CHECK: dx 7.4105 expect 7.4105
; CHECK-NEXT: dx -14.8210 expect -14.8210
; CHECK-NEXT: dx 29.6420 expect 29.6420
; CHECK-NEXT: dx 3.7052 expect 3.7052
; CHECK-NEXT: dx 22.2315 expect 22.2315
; CHECK-NEXT: dx -11.1157 expect -11.1157
