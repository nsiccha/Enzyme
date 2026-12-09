; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; padding_phi.ll's f, differentiated as a callee whose result the reverse
; pass reads, so in split mode. There, preprocessing moves f's stack slots to
; the heap before type analysis; each allocation that replaces a slot records
; the slot's declared type (enzyme_fromstack), whose padding is still padding.
; As in EpiNow2's wasm32 build, one path passes the padding through a select
; first, whose reverse pass must not need a type to add a derivative in.
;
; g(x, n) = f(x, n)^2 / 2, so dg/dx_i = f(x, n) 12 x_i; f = 34.875 here.

; CHECK: dx 209.250000 -523.125000 837.000000 dz 0.000000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [19 x i8] c"dx %f %f %f dz %f\0A\00"

%rec = type { i32, ptr, i64 }

declare ptr @malloc(i64)

define void @make(ptr noalias sret(%rec) align 8 %out, i64 %n) noinline {
entry:
  %bytes = shl i64 %n, 3
  %data = call ptr @malloc(i64 %bytes)
  store i32 1, ptr %out, align 8, !tbaa !8
  %datap = getelementptr inbounds i8, ptr %out, i64 8
  store ptr %data, ptr %datap, align 8, !tbaa !1
  %lenp = getelementptr inbounds i8, ptr %out, i64 16
  store i64 %n, ptr %lenp, align 8, !tbaa !4
  ret void
}

define double @total(ptr byval(%rec) align 8 %r, double %w) noinline {
entry:
  %datap = getelementptr inbounds i8, ptr %r, i64 8
  %data = load ptr, ptr %datap, align 8, !tbaa !1
  %lenp = getelementptr inbounds i8, ptr %r, i64 16
  %len = load i64, ptr %lenp, align 8, !tbaa !4
  %any = icmp sgt i64 %len, 0
  br i1 %any, label %loop, label %done

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %v = load double, ptr %p, align 8, !tbaa !6
  %wv = fmul double %w, %v
  %s.next = fadd double %s, %wv
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %i.next, %len
  br i1 %more, label %loop, label %done

done:
  %res = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  ret double %res
}

define double @f(ptr %x, i64 %n) noinline {
entry:
  %tmp = alloca %rec, align 8
  %c1 = alloca %rec, align 8
  %c2 = alloca %rec, align 8
  %c3 = alloca %rec, align 8
  call void @make(ptr sret(%rec) align 8 %tmp, i64 %n)
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %none, label %fill

none:
  %lenp0 = getelementptr inbounds i8, ptr %tmp, i64 16
  %len0 = load i64, ptr %lenp0, align 8, !tbaa !4
  %datap0 = getelementptr inbounds i8, ptr %tmp, i64 8
  %data0 = load ptr, ptr %datap0, align 8, !tbaa !1
  %tag0 = load i32, ptr %tmp, align 8, !tbaa !8
  %padp0 = getelementptr inbounds i8, ptr %tmp, i64 4
  %pad0 = load i32, ptr %padp0, align 4
  br label %join

fill:
  %datapf = getelementptr inbounds i8, ptr %tmp, i64 8
  %data = load ptr, ptr %datapf, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %fill ], [ %i.next, %loop ]
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xv = load double, ptr %xp, align 8, !tbaa !6
  %sq = fmul double %xv, %xv
  %dp = getelementptr inbounds double, ptr %data, i64 %i
  store double %sq, ptr %dp, align 8, !tbaa !6
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %i.next, %n
  br i1 %more, label %loop, label %filled

filled:
  %tag1 = load i32, ptr %tmp, align 8, !tbaa !8
  %padp1 = getelementptr inbounds i8, ptr %tmp, i64 4
  %pad1 = load i32, ptr %padp1, align 4
  %datap1 = getelementptr inbounds i8, ptr %tmp, i64 8
  %data1 = load ptr, ptr %datap1, align 8, !tbaa !1
  %lenp1 = getelementptr inbounds i8, ptr %tmp, i64 16
  %len1 = load i64, ptr %lenp1, align 8, !tbaa !4
  %ok1 = icmp sgt i64 %len1, 0
  %pad1s = select i1 %ok1, i32 %pad1, i32 undef
  br label %join

join:
  %tag = phi i32 [ %tag0, %none ], [ %tag1, %filled ]
  %pad = phi i32 [ %pad0, %none ], [ %pad1s, %filled ]
  %d = phi ptr [ %data0, %none ], [ %data1, %filled ]
  %len = phi i64 [ %len0, %none ], [ %len1, %filled ]
  store i32 %tag, ptr %c1, align 8, !tbaa !8
  %c1pad = getelementptr inbounds i8, ptr %c1, i64 4
  store i32 %pad, ptr %c1pad, align 4
  %c1data = getelementptr inbounds i8, ptr %c1, i64 8
  store ptr %d, ptr %c1data, align 8, !tbaa !1
  %c1len = getelementptr inbounds i8, ptr %c1, i64 16
  store i64 %len, ptr %c1len, align 8, !tbaa !4
  %t1 = call double @total(ptr byval(%rec) align 8 %c1, double 1.0)
  store i32 %tag, ptr %c2, align 8, !tbaa !8
  %c2pad = getelementptr inbounds i8, ptr %c2, i64 4
  store i32 %pad, ptr %c2pad, align 4
  %c2data = getelementptr inbounds i8, ptr %c2, i64 8
  store ptr %d, ptr %c2data, align 8, !tbaa !1
  %c2len = getelementptr inbounds i8, ptr %c2, i64 16
  store i64 %len, ptr %c2len, align 8, !tbaa !4
  %t2 = call double @total(ptr byval(%rec) align 8 %c2, double 2.0)
  store i32 %tag, ptr %c3, align 8, !tbaa !8
  %c3pad = getelementptr inbounds i8, ptr %c3, i64 4
  store i32 %pad, ptr %c3pad, align 4
  %c3data = getelementptr inbounds i8, ptr %c3, i64 8
  store ptr %d, ptr %c3data, align 8, !tbaa !1
  %c3len = getelementptr inbounds i8, ptr %c3, i64 16
  store i64 %len, ptr %c3len, align 8, !tbaa !4
  %t3 = call double @total(ptr byval(%rec) align 8 %c3, double 3.0)
  %s12 = fadd double %t1, %t2
  %s = fadd double %s12, %t3
  ret double %s
}

define double @g(ptr %x, i64 %n) {
entry:
  %r = call double @f(ptr %x, i64 %n)
  %sq = fmul double %r, %r
  %h = fmul double %sq, 5.000000e-01
  ret double %h
}

declare double @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define i32 @main() {
entry:
  %x = alloca [3 x double], align 8
  %dx = alloca [3 x double], align 8
  %dz = alloca double, align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  store double 5.000000e-01, ptr %x, align 8
  store double -1.250000e+00, ptr %x1, align 8
  store double 2.000000e+00, ptr %x2, align 8
  call void @llvm.memset.p0.i64(ptr %dx, i8 0, i64 24, i1 false)
  store double 0.000000e+00, ptr %dz, align 8
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @g, ptr %x, ptr %dx, metadata !"enzyme_const", i64 3)
  %r0 = call double (ptr, ...) @__enzyme_autodiff(ptr @g, ptr %x, ptr %dz, metadata !"enzyme_const", i64 0)
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %dx2 = getelementptr inbounds double, ptr %dx, i64 2
  %d0 = load double, ptr %dx, align 8
  %d1 = load double, ptr %dx1, align 8
  %d2 = load double, ptr %dx2, align 8
  %z = load double, ptr %dz, align 8
  %p = call i32 (ptr, ...) @printf(ptr @.str, double %d0, double %d1, double %d2, double %z)
  ret i32 0
}

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

!0 = !{!"Simple C++ TBAA"}
!1 = !{!2, !2, i64 0}
!2 = !{!"any pointer", !3, i64 0}
!3 = !{!"omnipotent char", !0, i64 0}
!4 = !{!5, !5, i64 0}
!5 = !{!"long long", !3, i64 0}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !3, i64 0}
!8 = !{!9, !9, i64 0}
!9 = !{!"int", !3, i64 0}
