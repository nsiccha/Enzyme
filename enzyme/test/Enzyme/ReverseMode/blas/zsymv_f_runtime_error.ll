;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -enzyme-runtime-error -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -enzyme-runtime-error -S | FileCheck %s

; Reverse mode refuses complex BLAS routines: with -enzyme-runtime-error the
; refusal is a call that reports it and exits, and the rest of the reverse
; rule is still emitted after it. The adjoint of y is scaled by beta, a
; complex (re, im) pair; that must not stop the compiler.

;                       uplo,                   n,                      alpha,                  A,   lda,                    x,   incx,                   beta,                   y,   incy
declare void @zsymv_64_(i8* nocapture readonly, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i8*, i8* nocapture readonly, i8* nocapture readonly, i8*, i8* nocapture readonly, i64)

define void @f(i8* noalias %y, i8* noalias %A, i8* noalias %x, i8* noalias %alpha, i8* noalias %beta) {
entry:
  %uplo = alloca i8, align 1
  %n = alloca i64, align 16
  %n_p = bitcast i64* %n to i8*
  %lda = alloca i64, align 16
  %lda_p = bitcast i64* %lda to i8*
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  store i8 76, i8* %uplo, align 1
  store i64 4, i64* %n, align 16
  store i64 4, i64* %lda, align 16
  store i64 1, i64* %incx, align 16
  store i64 1, i64* %incy, align 16
  call void @zsymv_64_(i8* %uplo, i8* %n_p, i8* %alpha, i8* %A, i8* %lda_p, i8* %x, i8* %incx_p, i8* %beta, i8* %y, i8* %incy_p, i64 1)
  ret void
}

declare dso_local void @__enzyme_autodiff(...)

define void @active(i8* %y, i8* %dy, i8* %A, i8* %x, i8* %alpha, i8* %beta) {
entry:
  call void (...) @__enzyme_autodiff(void (i8*,i8*,i8*,i8*,i8*)* @f, metadata !"enzyme_dup", i8* %y, i8* %dy, metadata !"enzyme_const", i8* %A, metadata !"enzyme_const", i8* %x, metadata !"enzyme_const", i8* %alpha, metadata !"enzyme_const", i8* %beta)
  ret void
}

; CHECK-LABEL: define internal void @diffef(i8* noalias %y, i8* %"y'",
; CHECK: invertentry:
; CHECK-NOT: call i32 @puts(
; CHECK: %[[SRC:.+]] = bitcast i8* %beta to <2 x double>*
; CHECK-NEXT: %[[B0:.+]] = load <2 x double>, <2 x double>* %[[SRC]]
; CHECK: store <2 x double> %conj, <2 x double>* %byref.conj
; CHECK: %[[B:.+]] = load <2 x double>, <2 x double>* %byref.conj
; CHECK-NEXT: %[[R:.+]] = extractelement <2 x double> %[[B]], i64 0
; CHECK-NEXT: %[[I:.+]] = extractelement <2 x double> %[[B]], i64 1
; CHECK-NEXT: %[[R0:.+]] = fcmp oeq double %[[R]], 0.000000e+00
; CHECK-NEXT: %[[I0:.+]] = fcmp oeq double %[[I]], 0.000000e+00
; CHECK-NEXT: %[[ISZERO:.+]] = and i1 %[[R0]], %[[I0]]
; CHECK-NEXT: br i1 %[[ISZERO]], label %beta.zero.i, label %beta.nonzero.i
; CHECK: beta.zero.i:
; CHECK-NEXT: %[[UNIT:.+]] = icmp eq i64 %abs.inc.i, 1
; CHECK-NEXT: br i1 %[[UNIT]], label %zero.memset.i, label %zero.strided.i
; CHECK: beta.gen.i:
; CHECK: call void @zscal_64_({{.*}}i8* %"y'",
; CHECK: zero.memset.i:
; CHECK-NEXT: %[[BYTES:.+]] = mul i64 %{{[0-9]+}}, 16
; CHECK-NEXT: call void @llvm.memset.p0i8.i64(i8* %"y'", i8 0, i64 %[[BYTES]], i1 false)
; CHECK: zero.strided.i:
; CHECK-NEXT: %[[BASE:.+]] = bitcast i8* %"y'" to <2 x double>*
; CHECK: zero.i:
; CHECK: %[[INDEX:.+]] = mul i64 %zero.j.i, %abs.inc.i
; CHECK-NEXT: %[[DST:.+]] = getelementptr inbounds <2 x double>, <2 x double>* %[[BASE]], i64 %[[INDEX]]
; CHECK-NEXT: store <2 x double> zeroinitializer, <2 x double>* %[[DST]],
; CHECK: ret void
