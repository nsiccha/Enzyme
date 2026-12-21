; RUN: if [ %llvmver -le 16 ]; then cat %s %S/symv_f_diag.ll | %opt %newLoadEnzyme -passes="enzyme" -enzyme-blas-copy=1 -enzyme-lapack-copy=1 -enzyme-detect-readthrow=0 -S | FileCheck %s; fi

; A previous SYMV specialization took typed pointers. The diagonal case
; passes four i8* arguments, which give the same helper name. Preserve
; the old declaration and emit a separate scaling helper for this call.
declare void @__enzyme_vec_scal_d_64__p0_p0_p0_p0(i64*, double*, double*, i64*)

; CHECK: declare void @__enzyme_vec_scal_d_64__p0_p0_p0_p0(i64*, double*, double*, i64*)
; CHECK-LABEL: define internal void @diffef(
; CHECK: call void @dscal_64_(i8*
; CHECK: __enzyme_vec_scal_d_64__p0_p0_p0_p0.1.exit:
; CHECK: define internal void @__enzyme_vec_scal_d_64__p0_p0_p0_p0.1(i8*
