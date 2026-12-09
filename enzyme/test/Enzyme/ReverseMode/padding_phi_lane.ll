; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; The record {int32_t tag; double *data; int64_t length;} is assigned from
; the non-inlined @make on one path only and passed on by value; on the other
; path it keeps its initial value {-1, NULL, 0}. Splitting the copy, SROA
; reads the tag and the four bytes of padding after it as one i64 (@lane),
; the SLP vectorizer as one <2 x i32> (@vlane), and a phi merges that with
; the constant 4294967295 or <i32 -1, i32 0>. Reverse stopped with "Cannot
; deduce type of phi": the padding rule skipped a load that also reads data,
; the phi joined the constant's {[-1]:Anything} with the lane's per-byte
; types by key, which left no type, and the reverse pass's test for a float
; counted a byte typed Anything as one. The tag bytes are now Integer, the
; padding bytes Anything, in the lane and in the phi, and neither is a float.
;
; f(x, n) = (1 + 2 + 3) * sum x_i^2, so df/dx_i = 12 x_i. The second call
; takes the n = 0 path into the phis.

; CHECK: i64 6.000000 -15.000000 24.000000 z 0.000000
; CHECK: vec 6.000000 -15.000000 24.000000 z 0.000000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [18 x i8] c"%s %f %f %f z %f\0A\00"
@.i64 = private unnamed_addr constant [4 x i8] c"i64\00"
@.vec = private unnamed_addr constant [4 x i8] c"vec\00"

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

define double @lane(ptr %x, i64 %n) {
entry:
  %tmp = alloca %rec, align 8
  %c1 = alloca %rec, align 8
  %c2 = alloca %rec, align 8
  %c3 = alloca %rec, align 8
  %some = icmp sgt i64 %n, 0
  br i1 %some, label %fill, label %join

fill:
  call void @make(ptr sret(%rec) align 8 %tmp, i64 %n)
  %datapf = getelementptr inbounds i8, ptr %tmp, i64 8
  %data = load ptr, ptr %datapf, align 8, !tbaa !1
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
  ; the tag and the padding after it, as SROA reads them
  %head1 = load i64, ptr %tmp, align 8
  %datap1 = getelementptr inbounds i8, ptr %tmp, i64 8
  %data1 = load ptr, ptr %datap1, align 8, !tbaa !1
  %lenp1 = getelementptr inbounds i8, ptr %tmp, i64 16
  %len1 = load i64, ptr %lenp1, align 8, !tbaa !4
  br label %join

join:
  %head = phi i64 [ 4294967295, %entry ], [ %head1, %filled ]
  %d = phi ptr [ null, %entry ], [ %data1, %filled ]
  %len = phi i64 [ 0, %entry ], [ %len1, %filled ]
  store i64 %head, ptr %c1, align 8
  %c1data = getelementptr inbounds i8, ptr %c1, i64 8
  store ptr %d, ptr %c1data, align 8, !tbaa !1
  %c1len = getelementptr inbounds i8, ptr %c1, i64 16
  store i64 %len, ptr %c1len, align 8, !tbaa !4
  %t1 = call double @total(ptr byval(%rec) align 8 %c1, double 1.0)
  store i64 %head, ptr %c2, align 8
  %c2data = getelementptr inbounds i8, ptr %c2, i64 8
  store ptr %d, ptr %c2data, align 8, !tbaa !1
  %c2len = getelementptr inbounds i8, ptr %c2, i64 16
  store i64 %len, ptr %c2len, align 8, !tbaa !4
  %t2 = call double @total(ptr byval(%rec) align 8 %c2, double 2.0)
  store i64 %head, ptr %c3, align 8
  %c3data = getelementptr inbounds i8, ptr %c3, i64 8
  store ptr %d, ptr %c3data, align 8, !tbaa !1
  %c3len = getelementptr inbounds i8, ptr %c3, i64 16
  store i64 %len, ptr %c3len, align 8, !tbaa !4
  %t3 = call double @total(ptr byval(%rec) align 8 %c3, double 3.0)
  %s12 = fadd double %t1, %t2
  %s = fadd double %s12, %t3
  ret double %s
}

define double @vlane(ptr %x, i64 %n) {
entry:
  %tmp = alloca %rec, align 8
  %c1 = alloca %rec, align 8
  %c2 = alloca %rec, align 8
  %c3 = alloca %rec, align 8
  %some = icmp sgt i64 %n, 0
  br i1 %some, label %fill, label %join

fill:
  call void @make(ptr sret(%rec) align 8 %tmp, i64 %n)
  %datapf = getelementptr inbounds i8, ptr %tmp, i64 8
  %data = load ptr, ptr %datapf, align 8, !tbaa !1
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
  ; the tag and the padding after it, as the SLP vectorizer reads them
  %head1 = load <2 x i32>, ptr %tmp, align 8
  %datap1 = getelementptr inbounds i8, ptr %tmp, i64 8
  %data1 = load ptr, ptr %datap1, align 8, !tbaa !1
  %lenp1 = getelementptr inbounds i8, ptr %tmp, i64 16
  %len1 = load i64, ptr %lenp1, align 8, !tbaa !4
  br label %join

join:
  %head = phi <2 x i32> [ <i32 -1, i32 0>, %entry ], [ %head1, %filled ]
  %d = phi ptr [ null, %entry ], [ %data1, %filled ]
  %len = phi i64 [ 0, %entry ], [ %len1, %filled ]
  store <2 x i32> %head, ptr %c1, align 8
  %c1data = getelementptr inbounds i8, ptr %c1, i64 8
  store ptr %d, ptr %c1data, align 8, !tbaa !1
  %c1len = getelementptr inbounds i8, ptr %c1, i64 16
  store i64 %len, ptr %c1len, align 8, !tbaa !4
  %t1 = call double @total(ptr byval(%rec) align 8 %c1, double 1.0)
  store <2 x i32> %head, ptr %c2, align 8
  %c2data = getelementptr inbounds i8, ptr %c2, i64 8
  store ptr %d, ptr %c2data, align 8, !tbaa !1
  %c2len = getelementptr inbounds i8, ptr %c2, i64 16
  store i64 %len, ptr %c2len, align 8, !tbaa !4
  %t2 = call double @total(ptr byval(%rec) align 8 %c2, double 2.0)
  store <2 x i32> %head, ptr %c3, align 8
  %c3data = getelementptr inbounds i8, ptr %c3, i64 8
  store ptr %d, ptr %c3data, align 8, !tbaa !1
  %c3len = getelementptr inbounds i8, ptr %c3, i64 16
  store i64 %len, ptr %c3len, align 8, !tbaa !4
  %t3 = call double @total(ptr byval(%rec) align 8 %c3, double 3.0)
  %s12 = fadd double %t1, %t2
  %s = fadd double %s12, %t3
  ret double %s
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
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %dx2 = getelementptr inbounds double, ptr %dx, i64 2
  store double 5.000000e-01, ptr %x, align 8
  store double -1.250000e+00, ptr %x1, align 8
  store double 2.000000e+00, ptr %x2, align 8
  call void @llvm.memset.p0.i64(ptr %dx, i8 0, i64 24, i1 false)
  store double 0.000000e+00, ptr %dz, align 8
  %r.lane = call double (ptr, ...) @__enzyme_autodiff(ptr @lane, ptr %x, ptr %dx, metadata !"enzyme_const", i64 3)
  %r0.lane = call double (ptr, ...) @__enzyme_autodiff(ptr @lane, ptr %x, ptr %dz, metadata !"enzyme_const", i64 0)
  %d0.lane = load double, ptr %dx, align 8
  %d1.lane = load double, ptr %dx1, align 8
  %d2.lane = load double, ptr %dx2, align 8
  %z.lane = load double, ptr %dz, align 8
  %p.lane = call i32 (ptr, ...) @printf(ptr @.str, ptr @.i64, double %d0.lane, double %d1.lane, double %d2.lane, double %z.lane)
  call void @llvm.memset.p0.i64(ptr %dx, i8 0, i64 24, i1 false)
  store double 0.000000e+00, ptr %dz, align 8
  %r.vlane = call double (ptr, ...) @__enzyme_autodiff(ptr @vlane, ptr %x, ptr %dx, metadata !"enzyme_const", i64 3)
  %r0.vlane = call double (ptr, ...) @__enzyme_autodiff(ptr @vlane, ptr %x, ptr %dz, metadata !"enzyme_const", i64 0)
  %d0.vlane = load double, ptr %dx, align 8
  %d1.vlane = load double, ptr %dx1, align 8
  %d2.vlane = load double, ptr %dx2, align 8
  %z.vlane = load double, ptr %dz, align 8
  %p.vlane = call i32 (ptr, ...) @printf(ptr @.str, ptr @.vec, double %d0.vlane, double %d1.vlane, double %d2.vlane, double %z.vlane)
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
