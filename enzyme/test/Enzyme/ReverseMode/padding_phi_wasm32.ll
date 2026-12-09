; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The wasm32 shape of padding_phi.ll, from the gradient of a model emitted by
; ReactiveKernels: rk_cpp::array {double *data; int64_t length;} has four
; bytes of padding between the 4-byte pointer and the 8-byte aligned
; int64_t, and SROA split its copy into a pointer, an i32 padding lane and
; an i64. The padding loads are typed Anything, so their phi no longer
; stops Reverse. The padding of each by-value copy's shadow takes the shadow
; of the padding it was copied from, as its pointer field does.

; CHECK: define internal void @diffef(ptr {{.*}}%x, ptr {{.*}}%"x'", i64 %n, double %differeturn)
; CHECK: %[[dpad:.+]] = phi i32 [ %"pad0'ipl", %none ], [ %"pad1'ipl", %filled ]
; CHECK: %pad = phi i32 [ %pad0, %none ], [ %pad1, %filled ]
; CHECK: store i32 %[[dpad]], ptr %"c1pad'ipg"
; CHECK: call void @diffetotal{{.*}}(ptr byval(%rec) align 8 %c3, ptr align 8 %"c3'ipa", double 3.000000e+00

target datalayout = "e-m:e-p:32:32-p10:8:8-p20:8:8-i64:64-i128:128-n32:64-S128-ni:1:10:20"
target triple = "wasm32-unknown-unknown"

%rec = type { ptr, i64 }

declare ptr @malloc(i32)

define void @make(ptr noalias sret(%rec) align 8 %out, i64 %n) noinline {
entry:
  %n32 = trunc i64 %n to i32
  %bytes = shl i32 %n32, 3
  %data = call ptr @malloc(i32 %bytes)
  store ptr %data, ptr %out, align 8, !tbaa !1
  %lenp = getelementptr inbounds i8, ptr %out, i32 8
  store i64 %n, ptr %lenp, align 8, !tbaa !4
  ret void
}

define double @total(ptr byval(%rec) align 8 %r, double %w) noinline {
entry:
  %data = load ptr, ptr %r, align 8, !tbaa !1
  %lenp = getelementptr inbounds i8, ptr %r, i32 8
  %len = load i64, ptr %lenp, align 8, !tbaa !4
  %any = icmp sgt i64 %len, 0
  br i1 %any, label %loop, label %done

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.0, %entry ], [ %s.next, %loop ]
  %i32 = trunc i64 %i to i32
  %p = getelementptr inbounds double, ptr %data, i32 %i32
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

define double @f(ptr %x, i64 %n) {
entry:
  %tmp = alloca %rec, align 8
  %c1 = alloca %rec, align 8
  %c2 = alloca %rec, align 8
  %c3 = alloca %rec, align 8
  call void @make(ptr sret(%rec) align 8 %tmp, i64 %n)
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %none, label %fill

none:
  %lenp0 = getelementptr inbounds i8, ptr %tmp, i32 8
  %len0 = load i64, ptr %lenp0, align 8, !tbaa !4
  %data0 = load ptr, ptr %tmp, align 8, !tbaa !1
  %padp0 = getelementptr inbounds i8, ptr %tmp, i32 4
  %pad0 = load i32, ptr %padp0, align 4
  br label %join

fill:
  %data = load ptr, ptr %tmp, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %fill ], [ %i.next, %loop ]
  %i32 = trunc i64 %i to i32
  %xp = getelementptr inbounds double, ptr %x, i32 %i32
  %xv = load double, ptr %xp, align 8, !tbaa !6
  %sq = fmul double %xv, %xv
  %dp = getelementptr inbounds double, ptr %data, i32 %i32
  store double %sq, ptr %dp, align 8, !tbaa !6
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %i.next, %n
  br i1 %more, label %loop, label %filled

filled:
  %data1 = load ptr, ptr %tmp, align 8, !tbaa !1
  %padp1 = getelementptr inbounds i8, ptr %tmp, i32 4
  %pad1 = load i32, ptr %padp1, align 4
  %lenp1 = getelementptr inbounds i8, ptr %tmp, i32 8
  %len1 = load i64, ptr %lenp1, align 8, !tbaa !4
  br label %join

join:
  %pad = phi i32 [ %pad0, %none ], [ %pad1, %filled ]
  %d = phi ptr [ %data0, %none ], [ %data1, %filled ]
  %len = phi i64 [ %len0, %none ], [ %len1, %filled ]
  store ptr %d, ptr %c1, align 8, !tbaa !1
  %c1pad = getelementptr inbounds i8, ptr %c1, i32 4
  store i32 %pad, ptr %c1pad, align 4
  %c1len = getelementptr inbounds i8, ptr %c1, i32 8
  store i64 %len, ptr %c1len, align 8, !tbaa !4
  %t1 = call double @total(ptr byval(%rec) align 8 %c1, double 1.0)
  store ptr %d, ptr %c2, align 8, !tbaa !1
  %c2pad = getelementptr inbounds i8, ptr %c2, i32 4
  store i32 %pad, ptr %c2pad, align 4
  %c2len = getelementptr inbounds i8, ptr %c2, i32 8
  store i64 %len, ptr %c2len, align 8, !tbaa !4
  %t2 = call double @total(ptr byval(%rec) align 8 %c2, double 2.0)
  store ptr %d, ptr %c3, align 8, !tbaa !1
  %c3pad = getelementptr inbounds i8, ptr %c3, i32 4
  store i32 %pad, ptr %c3pad, align 4
  %c3len = getelementptr inbounds i8, ptr %c3, i32 8
  store i64 %len, ptr %c3len, align 8, !tbaa !4
  %t3 = call double @total(ptr byval(%rec) align 8 %c3, double 3.0)
  %s12 = fadd double %t1, %t2
  %s = fadd double %s12, %t3
  ret double %s
}

declare double @__enzyme_autodiff(ptr, ...)

define void @df(ptr %x, ptr %dx, i64 %n) {
entry:
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, metadata !"enzyme_const", i64 %n)
  ret void
}

!0 = !{!"Simple C++ TBAA"}
!1 = !{!2, !2, i64 0}
!2 = !{!"any pointer", !3, i64 0}
!3 = !{!"omnipotent char", !0, i64 0}
!4 = !{!5, !5, i64 0}
!5 = !{!"long long", !3, i64 0}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !3, i64 0}
