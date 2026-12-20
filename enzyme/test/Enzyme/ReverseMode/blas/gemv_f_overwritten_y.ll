;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := alpha A x + beta y. The adjoint of what y held before the call is
; beta * dy, with BLAS semantics for beta: beta == 0 overwrites y without
; reading it, so its adjoint must be overwritten with zero as well. scal(beta,
; dy) multiplies, and 0 * NaN is NaN: a shadow that is used again (the same
; output buffer in a second reverse pass) then keeps the NaN.

;                       trans,                  M,                       N,                     alpha,                  A,    lda,                    x,  , incx,                  beta,                    y,  incy
declare void @dgemv_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8* , i8* nocapture readonly, i8*, i8* nocapture readonly, i8* nocapture readonly, i8* , i8* nocapture readonly, i64)

define void @f(i8* noalias %y, i8* noalias %A, i8* noalias %x, i8* noalias %alpha, i8* noalias %beta) {
entry:
  %transa = alloca i8, align 1
  %m = alloca i64, align 16
  %m_p = bitcast i64* %m to i8*
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %lda = alloca i64, align 16
  %lda_p = bitcast i64* %lda to i8*
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  store i8 78, i8* %transa, align 1
  store i64 4, i64* %m, align 16
  store i64 4, i64* %n, align 16
  store i64 4, i64* %lda, align 16
  store i64 1, i64* %incx, align 16
  store i64 -2, i64* %incy, align 16
  call void @dgemv_64_(i8* %transa, i8* %m_p, i8* %n_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %x, i8* %incx_p, i8* %beta, i8* %y, i8* %incy_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %y, i8* %dy, i8* %A, i8* %x, i8* %alpha, i8* %beta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %y, i8* %dy, metadata !"enzyme_const", i8* %A, metadata !"enzyme_const", i8* %x, metadata !"enzyme_const", i8* %alpha, metadata !"enzyme_const", i8* %beta)
  ret void
}

; CHECK-LABEL: define internal void @diffef(i8* noalias %y, i8* %"y'",
; CHECK: call void @dgemv_64_({{.*}}i8* %beta, i8* %y, i8* %incy_p,
; CHECK: invertentry:
; CHECK: %[[SRC:.+]] = bitcast i8* %beta to double*
; CHECK: %[[B:.+]] = load double, double* %[[SRC]]
; CHECK-NEXT: %[[ISZERO:.+]] = fcmp oeq double %[[B]], 0.000000e+00
; CHECK-NEXT: br i1 %[[ISZERO]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK-NEXT: %[[UNIT:.+]] = icmp eq i64 %abs.inc.i, 1
; CHECK-NEXT: br i1 %[[UNIT]], label %zero.memset.i, label %zero.strided.i
; CHECK: beta.gen.i:
; CHECK: call void @dscal_64_({{.*}}i8* %"y'",
; CHECK: zero.memset.i:
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %{{[0-9]+}}, 8
; CHECK-NEXT: call void @llvm.memset.p0i8.i64(i8* %"y'", i8 0, i64 %[[BYTES]], i1 false)
; CHECK: zero.strided.i:
; CHECK-NEXT: %[[BASE:.+]] = bitcast i8* %"y'" to double*
; CHECK: zero.i:
; CHECK: %[[INDEX:.+]] = mul i64 %zero.j.i, %abs.inc.i
; CHECK-NEXT: %[[DST:.+]] = getelementptr inbounds double, double* %[[BASE]], i64 %[[INDEX]]
; CHECK-NEXT: store double 0.000000e+00, double* %[[DST]],
; CHECK: ret void
