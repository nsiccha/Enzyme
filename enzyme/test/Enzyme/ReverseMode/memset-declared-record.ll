; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; std::vector's push_back of a record { f, nullptr, nullptr }, as clang -O2
; compiles a loop of them (pocketfft's rfftp::factorize), carries the
; vector's end in a phi and zeroes the record's two pointer fields with one
; 16-byte memset 8 bytes past the end. Type analysis knows the record's
; fields where the program reads them, at the vector's begin, but nothing
; past the end, so the reverse pass stopped with "Cannot deduce type of
; memset". The pointer TBAA of both the end and the begin declares a
; pointer to the record: the memset takes the types the begin's record has
; at those bytes, two pointers.
; @factors appends each factor f >= 2 of n to the vector, then points field
; tw of record k at mem[k] = 1 / f. @model scales c = x by 1 + *tw for each
; record and returns sum(c^2), so the gradient is 2 x prod(1 + 1/f)^2. With
; n = 6 the vector grows for 2, takes 3 in place and grows again for 6.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [21 x i8] c"dx %.4f expect %.4f\0A\00", align 1

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define void @factors(i64 %n, ptr %mem, ptr %v) noinline {
entry:
  %v.end = getelementptr inbounds i8, ptr %v, i64 8
  %v.cap = getelementptr inbounds i8, ptr %v, i64 16
  %end0 = load ptr, ptr %v.end, align 8, !tbaa !10
  br label %loop

loop:
  %f = phi i64 [ 2, %entry ], [ %f.next, %latch ]
  %end = phi ptr [ %end0, %entry ], [ %end2, %latch ]
  %r = urem i64 %n, %f
  %isf = icmp eq i64 %r, 0
  br i1 %isf, label %push, label %latch

push:
  %cap = load ptr, ptr %v.cap, align 8, !tbaa !11
  %full = icmp eq ptr %end, %cap
  br i1 %full, label %grow, label %fits

fits:
  store i64 %f, ptr %end, align 8, !tbaa !12
  %e8 = getelementptr inbounds i8, ptr %end, i64 8
  %e24 = getelementptr inbounds i8, ptr %end, i64 24
  call void @llvm.memset.p0.i64(ptr align 8 %e8, i8 0, i64 16, i1 false)
  store ptr %e24, ptr %v.end, align 8, !tbaa !10
  br label %latch

grow:
  %begin = load ptr, ptr %v, align 8, !tbaa !9
  %bi = ptrtoint ptr %begin to i64
  %ei = ptrtoint ptr %end to i64
  %sz = sub i64 %ei, %bi
  %count = udiv exact i64 %sz, 24
  %twice = shl i64 %count, 1
  %empty = icmp eq i64 %count, 0
  %ncount = select i1 %empty, i64 2, i64 %twice
  %ncb = mul i64 %ncount, 24
  %nb = call noalias ptr @malloc(i64 %ncb)
  %slot = getelementptr inbounds i8, ptr %nb, i64 %sz
  store i64 %f, ptr %slot, align 8, !tbaa !12
  %s8 = getelementptr inbounds i8, ptr %slot, i64 8
  call void @llvm.memset.p0.i64(ptr align 8 %s8, i8 0, i64 16, i1 false)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %nb, ptr align 8 %begin, i64 %sz, i1 false)
  call void @free(ptr %begin)
  %s24 = getelementptr inbounds i8, ptr %slot, i64 24
  %ncap = getelementptr inbounds { i64, ptr, ptr }, ptr %nb, i64 %ncount
  store ptr %nb, ptr %v, align 8, !tbaa !9
  store ptr %s24, ptr %v.end, align 8, !tbaa !10
  store ptr %ncap, ptr %v.cap, align 8, !tbaa !11
  br label %latch

latch:
  %end2 = phi ptr [ %end, %loop ], [ %e24, %fits ], [ %s24, %grow ]
  %f.next = add nuw i64 %f, 1
  %more = icmp ule i64 %f.next, %n
  br i1 %more, label %loop, label %tw

tw:
  %b = load ptr, ptr %v, align 8, !tbaa !9
  %count.b = ptrtoint ptr %end2 to i64
  %begin.b = ptrtoint ptr %b to i64
  %bytes = sub i64 %count.b, %begin.b
  %records = udiv exact i64 %bytes, 24
  br label %twloop

twloop:
  %k = phi i64 [ 0, %tw ], [ %k.next, %twloop ]
  %mk = getelementptr inbounds double, ptr %mem, i64 %k
  %fk.p = getelementptr inbounds { i64, ptr, ptr }, ptr %b, i64 %k, i32 0
  %tw.p = getelementptr inbounds { i64, ptr, ptr }, ptr %b, i64 %k, i32 1
  store ptr %mk, ptr %tw.p, align 8, !tbaa !14
  %fk = load i64, ptr %fk.p, align 8, !tbaa !15
  %fd = uitofp i64 %fk to double
  %inv = fdiv double 1.000000e+00, %fd
  store double %inv, ptr %mk, align 8, !tbaa !17
  %k.next = add nuw i64 %k, 1
  %twdone = icmp eq i64 %k.next, %records
  br i1 %twdone, label %exit, label %twloop

exit:
  ret void
}

define double @model(ptr %x, i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %c = call noalias ptr @malloc(i64 %bytes)
  %mem = call noalias ptr @malloc(i64 %bytes)
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %c, ptr align 8 %x, i64 %bytes, i1 false)
  %v = alloca { ptr, ptr, ptr }, align 8
  call void @llvm.memset.p0.i64(ptr align 8 %v, i8 0, i64 24, i1 false)
  call void @factors(i64 %n, ptr %mem, ptr %v)
  %b = load ptr, ptr %v, align 8, !tbaa !9
  %v.end = getelementptr inbounds i8, ptr %v, i64 8
  %e = load ptr, ptr %v.end, align 8, !tbaa !10
  br label %recs

recs:
  %p = phi ptr [ %b, %entry ], [ %p.next, %scaled ]
  %tw.p = getelementptr inbounds i8, ptr %p, i64 8
  %tw = load ptr, ptr %tw.p, align 8, !tbaa !14
  %t = load double, ptr %tw, align 8, !tbaa !17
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
  %p.next = getelementptr inbounds i8, ptr %p, i64 24
  %rdone = icmp eq ptr %p.next, %e
  br i1 %rdone, label %sum, label %recs

sum:
  %j = phi i64 [ 0, %scaled ], [ %j.next, %sum ]
  %acc = phi double [ 0.000000e+00, %scaled ], [ %acc.next, %sum ]
  %cj = getelementptr inbounds double, ptr %c, i64 %j
  %cjv = load double, ptr %cj, align 8, !tbaa !17
  %v2 = fmul double %cjv, %cjv
  %acc.next = fadd double %acc, %v2
  %j.next = add nuw i64 %j, 1
  %done = icmp eq i64 %j.next, %n
  br i1 %done, label %out, label %sum

out:
  call void @free(ptr %b)
  call void @free(ptr %c)
  call void @free(ptr %mem)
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
  ; 2 x (3/2 * 4/3 * 7/6)^2 = 98 x / 9
  %xe = fmul double %xj, 9.800000e+01
  %expect = fdiv double %xe, 9.000000e+00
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
!5 = !{!"p1 double", !2, i64 0}
!6 = !{!"p1 _ZTS3rec", !2, i64 0}
!7 = !{!"_ZTS3vec", !6, i64 0, !6, i64 8, !6, i64 16}
!8 = !{!"_ZTS3rec", !3, i64 0, !5, i64 8, !5, i64 16}
!9 = !{!7, !6, i64 0}
!10 = !{!7, !6, i64 8}
!11 = !{!7, !6, i64 16}
!12 = !{!3, !3, i64 0}
!14 = !{!8, !5, i64 8}
!15 = !{!8, !3, i64 0}
!17 = !{!4, !4, i64 0}

; CHECK: dx 5.4444 expect 5.4444
; CHECK-NEXT: dx -10.8889 expect -10.8889
; CHECK-NEXT: dx 21.7778 expect 21.7778
; CHECK-NEXT: dx 2.7222 expect 2.7222
; CHECK-NEXT: dx 16.3333 expect 16.3333
; CHECK-NEXT: dx -8.1667 expect -8.1667
