; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; A generic vector keeps its elements behind `void *data` and grows by
; copying the old buffer with memcpy, where nothing says what the elements
; are: they are typed by the read in vec_get, through the same field. The
; module's TBAA names pointees (`p1 double`, for @last_input), so the field's
; `any pointer` tag marks a type-erased slot. A pointer stored there carries
; no element type into it (type-erased-owner-list.ll); a load through it still
; does, and the buffer stored next takes it, or the copy cannot be typed
; ("Cannot deduce type of copy").
;
; As C (clang -O1, simplified):
;
;   typedef struct { void *data; long n, cap, elsize; } vec;
;   void vec_push(vec *v, const void *x) {
;     if (v->n == v->cap) {
;       void *nd = malloc(2 * v->cap * v->elsize);
;       memcpy(nd, v->data, v->n * v->elsize);
;       free(v->data); v->data = nd; v->cap *= 2;
;     }
;     memcpy((char *)v->data + v->n * v->elsize, x, v->elsize); v->n++;
;   }
;   double vec_get(const vec *v, long i) { return ((const double *)v->data)[i]; }
;   double f(const double *x, long n) {
;     vec v = {malloc(sizeof(double)), 0, 1, sizeof(double)};
;     for (long i = 0; i < n; ++i) { double y = x[i] * x[i]; vec_push(&v, &y); }
;     double s = 0;
;     for (long i = 0; i < n; ++i) s += vec_get(&v, i) * x[i];
;     free(v.data);
;     return s;
;   }
;
; f(x) = sum_i x_i^3, so df/dx_i = 3 x_i^2: at x = {0.5, -1.5, 2, 3, -0.25},
; f = 31.734375 and the gradient is {0.75, 6.75, 12, 27, 0.1875}.

; CHECK: f 31.734375 dx 0.750000 6.750000 12.000000 27.000000 0.187500

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@last_input = global ptr null, align 8
@.str = private unnamed_addr constant [24 x i8] c"f %f dx %f %f %f %f %f\0A\00"

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(ptr, ...)

define void @vec_push(ptr %v, ptr %x) noinline {
entry:
  %np = getelementptr inbounds i8, ptr %v, i64 8
  %n = load i64, ptr %np, align 8, !tbaa !5
  %capp = getelementptr inbounds i8, ptr %v, i64 16
  %cap = load i64, ptr %capp, align 8, !tbaa !11
  %elsizep = getelementptr inbounds i8, ptr %v, i64 24
  %full = icmp eq i64 %n, %cap
  br i1 %full, label %grow, label %append

grow:
  %cap2 = shl nsw i64 %cap, 1
  %elsize = load i64, ptr %elsizep, align 8, !tbaa !12
  %bytes = mul nsw i64 %cap2, %elsize
  %nd = call noalias ptr @malloc(i64 %bytes)
  %old = load ptr, ptr %v, align 8, !tbaa !13
  %used = mul nsw i64 %elsize, %n
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %nd, ptr align 1 %old, i64 %used, i1 false)
  call void @free(ptr %old)
  store ptr %nd, ptr %v, align 8, !tbaa !13
  store i64 %cap2, ptr %capp, align 8, !tbaa !11
  br label %append

append:
  %data = load ptr, ptr %v, align 8, !tbaa !13
  %n2 = load i64, ptr %np, align 8, !tbaa !5
  %elsize2 = load i64, ptr %elsizep, align 8, !tbaa !12
  %off = mul nsw i64 %elsize2, %n2
  %end = getelementptr inbounds i8, ptr %data, i64 %off
  call void @llvm.memcpy.p0.p0.i64(ptr align 1 %end, ptr align 1 %x, i64 %elsize2, i1 false)
  %n3 = add nsw i64 %n2, 1
  store i64 %n3, ptr %np, align 8, !tbaa !5
  ret void
}

define double @vec_get(ptr %v, i64 %i) noinline {
entry:
  %data = load ptr, ptr %v, align 8, !tbaa !13
  %p = getelementptr inbounds double, ptr %data, i64 %i
  %e = load double, ptr %p, align 8, !tbaa !14
  ret double %e
}

; n >= 1
define double @f(ptr %x, i64 %n) {
entry:
  %v = alloca { ptr, i64, i64, i64 }, align 8
  %y = alloca double, align 8
  %buf = call noalias ptr @malloc(i64 8)
  store ptr %buf, ptr %v, align 8, !tbaa !13
  %np = getelementptr inbounds i8, ptr %v, i64 8
  store i64 0, ptr %np, align 8, !tbaa !5
  %capp = getelementptr inbounds i8, ptr %v, i64 16
  store i64 1, ptr %capp, align 8, !tbaa !11
  %elsizep = getelementptr inbounds i8, ptr %v, i64 24
  store i64 8, ptr %elsizep, align 8, !tbaa !12
  br label %push

push:
  %i = phi i64 [ 0, %entry ], [ %inext, %push ]
  %xip = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xip, align 8, !tbaa !14
  %sq = fmul double %xi, %xi
  store double %sq, ptr %y, align 8, !tbaa !14
  call void @vec_push(ptr %v, ptr %y)
  %inext = add nuw nsw i64 %i, 1
  %more = icmp slt i64 %inext, %n
  br i1 %more, label %push, label %sum

sum:
  %j = phi i64 [ 0, %push ], [ %jnext, %sum ]
  %s = phi double [ 0.000000e+00, %push ], [ %s2, %sum ]
  %e = call double @vec_get(ptr %v, i64 %j)
  %xjp = getelementptr inbounds double, ptr %x, i64 %j
  %xj = load double, ptr %xjp, align 8, !tbaa !14
  %t = fmul double %e, %xj
  %s2 = fadd double %s, %t
  %jnext = add nuw nsw i64 %j, 1
  %smore = icmp slt i64 %jnext, %n
  br i1 %smore, label %sum, label %done

done:
  %data = load ptr, ptr %v, align 8, !tbaa !13
  call void @free(ptr %data)
  ret double %s2
}

define i32 @main() {
entry:
  %x = alloca [5 x double], align 8
  %dx = alloca [5 x double], align 8
  store ptr %x, ptr @last_input, align 8, !tbaa !20
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %x2 = getelementptr inbounds double, ptr %x, i64 2
  %x3 = getelementptr inbounds double, ptr %x, i64 3
  %x4 = getelementptr inbounds double, ptr %x, i64 4
  store double 5.000000e-01, ptr %x, align 8
  store double -1.500000e+00, ptr %x1, align 8
  store double 2.000000e+00, ptr %x2, align 8
  store double 3.000000e+00, ptr %x3, align 8
  store double -2.500000e-01, ptr %x4, align 8
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %dx2 = getelementptr inbounds double, ptr %dx, i64 2
  %dx3 = getelementptr inbounds double, ptr %dx, i64 3
  %dx4 = getelementptr inbounds double, ptr %dx, i64 4
  store double 0.000000e+00, ptr %dx, align 8
  store double 0.000000e+00, ptr %dx1, align 8
  store double 0.000000e+00, ptr %dx2, align 8
  store double 0.000000e+00, ptr %dx3, align 8
  store double 0.000000e+00, ptr %dx4, align 8
  %fv = call double @f(ptr %x, i64 5)
  %unused = call double (ptr, ...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, metadata !"enzyme_const", i64 5)
  %d0 = load double, ptr %dx, align 8
  %d1 = load double, ptr %dx1, align 8
  %d2 = load double, ptr %dx2, align 8
  %d3 = load double, ptr %dx3, align 8
  %d4 = load double, ptr %dx4, align 8
  %p = call i32 (ptr, ...) @printf(ptr @.str, double %fv, double %d0, double %d1, double %d2, double %d3, double %d4)
  ret i32 0
}

!9 = !{!"Simple C/C++ TBAA"}
!8 = !{!"omnipotent char", !9, i64 0}
!7 = !{!"any pointer", !8, i64 0}
!10 = !{!"long", !8, i64 0}
!6 = !{!"", !7, i64 0, !10, i64 8, !10, i64 16, !10, i64 24}
!5 = !{!6, !10, i64 8}
!11 = !{!6, !10, i64 16}
!12 = !{!6, !10, i64 24}
!13 = !{!6, !7, i64 0}
!15 = !{!"double", !8, i64 0}
!14 = !{!15, !15, i64 0}
!21 = !{!"p1 double", !7, i64 0}
!20 = !{!21, !21, i64 0}
