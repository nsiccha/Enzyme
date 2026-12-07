; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; The list of type-erased-owner-list.ll, but each array is read back from the
; list's head after it is pushed: `ctx->first->data` is read as a `double *`,
; and after the next push as an `int64_t *`. Loads through one place exchange
; types with it, so the place takes both layouts ("Illegal updateAnalysis" in
; top<long>), whether or not TBAA names pointees. Stores telling memory only
; what kind each byte is (memory retry step 1) still conflict; loads doing so
; too (step 2) do not, and the gradient is exact.
;
; As C++:
;
;   template<class T> void push(context& ctx, int64_t n);  // a node and T[n]
;   template<class T> T* top(context& ctx) { return (T*)ctx.first->data; }
;   double f(const double* q, int64_t n) {
;     context ctx{nullptr};
;     push<double>(ctx, n); double* v = top<double>(ctx);
;     for (int64_t i = 0; i < n; ++i) v[i] = 2.0 * q[i];
;     push<int64_t>(ctx, n); int64_t* k = top<int64_t>(ctx);
;     for (int64_t i = 0; i < n; ++i) k[i] = n - 1 - i;
;     double s = 0.0;
;     for (int64_t i = 0; i < n; ++i) s += v[k[i]] * q[i];
;     release(ctx);
;     return s;
;   }
;
; f(q) = sum_i 2 q[n-1-i] q[i], so df/dq_j = 4 q[n-1-j]; at q = {0.5, 1.5,
; -2, 3}, f = -6 and the gradient is {12, -8, 6, 2}.

; CHECK: f -6.000000 dq 12.000000 -8.000000 6.000000 2.000000

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [21 x i8] c"f %f dq %f %f %f %f\0A\00"

declare noalias ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(ptr, ...)

define void @push_double(ptr %ctx, i64 %n) noinline {
entry:
  %slot = call noalias ptr @malloc(i64 16)
  %bytes = shl i64 %n, 3
  %data = call noalias ptr @malloc(i64 %bytes)
  store ptr %data, ptr %slot, align 8, !tbaa !5
  %first = load ptr, ptr %ctx, align 8, !tbaa !1
  %nextp = getelementptr inbounds i8, ptr %slot, i64 8
  store ptr %first, ptr %nextp, align 8, !tbaa !8
  store ptr %slot, ptr %ctx, align 8, !tbaa !1
  ret void
}

define ptr @top_double(ptr %ctx) noinline {
entry:
  %first = load ptr, ptr %ctx, align 8, !tbaa !1
  %data = load ptr, ptr %first, align 8, !tbaa !5
  ret ptr %data
}

define void @push_long(ptr %ctx, i64 %n) noinline {
entry:
  %slot = call noalias ptr @malloc(i64 16)
  %bytes = shl i64 %n, 3
  %data = call noalias ptr @malloc(i64 %bytes)
  store ptr %data, ptr %slot, align 8, !tbaa !5
  %first = load ptr, ptr %ctx, align 8, !tbaa !1
  %nextp = getelementptr inbounds i8, ptr %slot, i64 8
  store ptr %first, ptr %nextp, align 8, !tbaa !8
  store ptr %slot, ptr %ctx, align 8, !tbaa !1
  ret void
}

define ptr @top_long(ptr %ctx) noinline {
entry:
  %first = load ptr, ptr %ctx, align 8, !tbaa !1
  %data = load ptr, ptr %first, align 8, !tbaa !5
  ret ptr %data
}

define void @release(ptr %ctx) noinline {
entry:
  %first = load ptr, ptr %ctx, align 8, !tbaa !1
  %empty = icmp eq ptr %first, null
  br i1 %empty, label %done, label %loop

loop:
  %o = phi ptr [ %first, %entry ], [ %next, %loop ]
  %nextp = getelementptr inbounds i8, ptr %o, i64 8
  %next = load ptr, ptr %nextp, align 8, !tbaa !8
  %data = load ptr, ptr %o, align 8, !tbaa !5
  call void @free(ptr %data)
  call void @free(ptr %o)
  %end = icmp eq ptr %next, null
  br i1 %end, label %done, label %loop

done:
  store ptr null, ptr %ctx, align 8, !tbaa !1
  ret void
}

; n >= 1
define double @f(ptr %q, i64 %n) {
entry:
  %ctx = alloca ptr, align 8
  store ptr null, ptr %ctx, align 8, !tbaa !1
  call void @push_double(ptr %ctx, i64 %n)
  %v = call ptr @top_double(ptr %ctx)
  br label %fillv

fillv:
  %i = phi i64 [ 0, %entry ], [ %inext, %fillv ]
  %qip = getelementptr inbounds double, ptr %q, i64 %i
  %qi = load double, ptr %qip, align 8, !tbaa !11
  %twice = fmul double %qi, 2.000000e+00
  %vip = getelementptr inbounds double, ptr %v, i64 %i
  store double %twice, ptr %vip, align 8, !tbaa !11
  %inext = add nuw nsw i64 %i, 1
  %vmore = icmp slt i64 %inext, %n
  br i1 %vmore, label %fillv, label %makek

makek:
  call void @push_long(ptr %ctx, i64 %n)
  %k = call ptr @top_long(ptr %ctx)
  %last = add nsw i64 %n, -1
  br label %fillk

fillk:
  %j = phi i64 [ 0, %makek ], [ %jnext, %fillk ]
  %rev = sub nsw i64 %last, %j
  %kjp = getelementptr inbounds i64, ptr %k, i64 %j
  store i64 %rev, ptr %kjp, align 8, !tbaa !13
  %jnext = add nuw nsw i64 %j, 1
  %kmore = icmp slt i64 %jnext, %n
  br i1 %kmore, label %fillk, label %sum

sum:
  %l = phi i64 [ 0, %fillk ], [ %lnext, %sum ]
  %s = phi double [ 0.000000e+00, %fillk ], [ %s2, %sum ]
  %klp = getelementptr inbounds i64, ptr %k, i64 %l
  %kl = load i64, ptr %klp, align 8, !tbaa !13
  %vkp = getelementptr inbounds double, ptr %v, i64 %kl
  %vk = load double, ptr %vkp, align 8, !tbaa !11
  %qlp = getelementptr inbounds double, ptr %q, i64 %l
  %ql = load double, ptr %qlp, align 8, !tbaa !11
  %t = fmul double %vk, %ql
  %s2 = fadd double %s, %t
  %lnext = add nuw nsw i64 %l, 1
  %smore = icmp slt i64 %lnext, %n
  br i1 %smore, label %sum, label %done

done:
  call void @release(ptr %ctx)
  ret double %s2
}

define i32 @main() {
entry:
  %q = alloca [4 x double], align 8
  %dq = alloca [4 x double], align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %q2 = getelementptr inbounds double, ptr %q, i64 2
  %q3 = getelementptr inbounds double, ptr %q, i64 3
  store double 5.000000e-01, ptr %q, align 8
  store double 1.500000e+00, ptr %q1, align 8
  store double -2.000000e+00, ptr %q2, align 8
  store double 3.000000e+00, ptr %q3, align 8
  %dq1 = getelementptr inbounds double, ptr %dq, i64 1
  %dq2 = getelementptr inbounds double, ptr %dq, i64 2
  %dq3 = getelementptr inbounds double, ptr %dq, i64 3
  store double 0.000000e+00, ptr %dq, align 8
  store double 0.000000e+00, ptr %dq1, align 8
  store double 0.000000e+00, ptr %dq2, align 8
  store double 0.000000e+00, ptr %dq3, align 8
  %fv = call double @f(ptr %q, i64 4)
  %unused = call double (ptr, ...) @__enzyme_autodiff(ptr @f, ptr %q, ptr %dq, metadata !"enzyme_const", i64 4)
  %d0 = load double, ptr %dq, align 8
  %d1 = load double, ptr %dq1, align 8
  %d2 = load double, ptr %dq2, align 8
  %d3 = load double, ptr %dq3, align 8
  %p = call i32 (ptr, ...) @printf(ptr @.str, double %fv, double %d0, double %d1, double %d2, double %d3)
  ret i32 0
}

!0 = !{!"Simple C++ TBAA"}
!14 = !{!"omnipotent char", !0, i64 0}
!3 = !{!"any pointer", !14, i64 0}
!4 = !{!"p1 _ZTS5owner", !3, i64 0}
!2 = !{!"_ZTS7context", !4, i64 0}
!1 = !{!2, !4, i64 0}
!6 = !{!"_ZTS5owner", !3, i64 0, !4, i64 8}
!5 = !{!6, !3, i64 0}
!8 = !{!6, !4, i64 8}
!12 = !{!"double", !14, i64 0}
!11 = !{!12, !12, i64 0}
!15 = !{!"long", !14, i64 0}
!13 = !{!15, !15, i64 0}
