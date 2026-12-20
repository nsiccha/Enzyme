;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := x with a constant x. The tangent of y is overwritten with zero, as y is.
; scal(0, dy) multiplies instead, and 0 * NaN is NaN: the tangent of a fresh
; forward shadow is not initialized.

;                       n,                      x,   incx,                   y,   incy
declare void @dcopy_64_(i8* nocapture readonly, i8*, i8* nocapture readonly, i8*, i8* nocapture readonly)

define void @f(i8* noalias %n, i8* noalias %x, i8* noalias %y) {
entry:
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  store i64 1, i64* %incx, align 16
  store i64 2, i64* %incy, align 16
  call void @dcopy_64_(i8* %n, i8* %x, i8* %incx_p, i8* %y, i8* %incy_p)
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @active(i8* %n, i8* %x, i8* %y, i8* %dy) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*,i8*,i8*)* @f, metadata !"enzyme_const", i8* %n, metadata !"enzyme_const", i8* %x, metadata !"enzyme_dup", i8* %y, i8* %dy)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef(i8* noalias %n, i8* noalias %x, i8* noalias %y, i8* %"y'")
; CHECK: store double 0.000000e+00, double* %byref.constant.fp.0.0
; CHECK: %[[B:.+]] = load double, double* %byref.constant.fp.0.0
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
; CHECK: call void @dcopy_64_(i8* %n, i8* %x, i8* %incx_p, i8* %y, i8* %incy_p)
; CHECK-NEXT: ret void
