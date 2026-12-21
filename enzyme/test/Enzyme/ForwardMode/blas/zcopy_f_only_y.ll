;RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi
;RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s

; y := x for complex vectors with a constant x. The tangent of y is overwritten
; with zero, as y is; each entry is a (re, im) pair of doubles.

;                       n,                      x,   incx,                   y,   incy
declare void @zcopy_64_(i8* nocapture readonly, i8*, i8* nocapture readonly, i8*, i8* nocapture readonly)

define void @f(i8* noalias %n, i8* noalias %x, i8* noalias %y) {
entry:
  %incx = alloca i64, align 16
  %incx_p = bitcast i64* %incx to i8*
  %incy = alloca i64, align 16
  %incy_p = bitcast i64* %incy to i8*
  store i64 1, i64* %incx, align 16
  store i64 2, i64* %incy, align 16
  call void @zcopy_64_(i8* %n, i8* %x, i8* %incx_p, i8* %y, i8* %incy_p)
  ret void
}

declare void @__enzyme_fwddiff(...)

define void @active(i8* %n, i8* %x, i8* %y, i8* %dy) {
entry:
  call void (...) @__enzyme_fwddiff(void (i8*,i8*,i8*)* @f, metadata !"enzyme_const", i8* %n, metadata !"enzyme_const", i8* %x, metadata !"enzyme_dup", i8* %y, i8* %dy)
  ret void
}

; CHECK-LABEL: define internal void @fwddiffef(i8* noalias %n, i8* noalias %x, i8* noalias %y, i8* %"y'")
; CHECK: store <2 x double> zeroinitializer, <2 x double>* %byref.constant.fp.0.0
; CHECK: %[[B:.+]] = load <2 x double>, <2 x double>* %byref.constant.fp.0.0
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
; CHECK: call void @zcopy_64_(i8* %n, i8* %x, i8* %incx_p, i8* %y, i8* %incy_p)
; CHECK-NEXT: ret void
