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

; CHECK: @.str = private unnamed_addr constant [71 x i8] c"symv\0AComplex inputs not yet supported in reverse mode for BLAS calls\0A\0A\00"

; CHECK: define internal void @diffef(i8* noalias %y, i8* %"y'", i8* noalias %A, i8* noalias %x, i8* noalias %alpha, i8* noalias %beta)
; CHECK: invertentry:                                      ; preds = %entry
; CHECK-NEXT:   %[[p:.+]] = call i32 @puts(i8* getelementptr inbounds ([71 x i8], [71 x i8]* @.str, i32 0, i32 0))
; CHECK-NEXT:   call void @exit(i32 1)
; CHECK-NEXT:   store i64 1, i64* %byref.int.one, align 4
; CHECK-NEXT:   %[[n1:.+]] = bitcast i8* %n_p to i64*
; CHECK-NEXT:   %[[n:.+]] = load i64, i64* %[[n1]], align 4
; CHECK-NEXT:   %[[inc1:.+]] = bitcast i8* %incy_p to i64*
; CHECK-NEXT:   %[[inc:.+]] = load i64, i64* %[[inc1]], align 4
; CHECK-NEXT:   %[[beta:.+]] = bitcast i8* %beta to double*
; CHECK-NEXT:   %[[bre:.+]] = load double, double* %[[beta]], align 8
; CHECK-NEXT:   %[[bimp:.+]] = getelementptr inbounds double, double* %[[beta]], i64 1
; CHECK-NEXT:   %[[bim:.+]] = load double, double* %[[bimp]], align 8
; CHECK-NEXT:   %[[neg:.+]] = sub i64 0, %[[inc]]
; CHECK-NEXT:   %[[isneg:.+]] = icmp slt i64 %[[inc]], 0
; CHECK-NEXT:   %[[ld:.+]] = select i1 %[[isneg]], i64 %[[neg]], i64 %[[inc]]
; CHECK-NEXT:   %[[out:.+]] = bitcast i8* %"y'" to [2 x double]*
; CHECK-NEXT:   %[[empty:.+]] = icmp sle i64 %[[n]], 0
; CHECK-NEXT:   %[[one1:.+]] = fcmp oeq double %[[bre]], 1.000000e+00
; CHECK-NEXT:   %[[one2:.+]] = fcmp oeq double %[[bim]], 0.000000e+00
; CHECK-NEXT:   %identity.i = and i1 %[[one1]], %[[one2]]
; CHECK-NEXT:   %[[skip:.+]] = or i1 %[[empty]], %identity.i
; CHECK-NEXT:   br i1 %[[skip]], label %__enzyme_scale_or_zero_complex_double_64.exit, label %init.i
; CHECK: init.i:                                           ; preds = %invertentry
; CHECK-NEXT:   %[[z1:.+]] = fcmp oeq double %[[bre]], 0.000000e+00
; CHECK-NEXT:   %[[z2:.+]] = fcmp oeq double %[[bim]], 0.000000e+00
; CHECK-NEXT:   %overwrite.i = and i1 %[[z1]], %[[z2]]
; CHECK-NEXT:   %[[contig:.+]] = icmp eq i64 %[[ld]], 1
; CHECK-NEXT:   br i1 %[[contig]], label %flat.i, label %col.i
; CHECK: flat.i:                                           ; preds = %init.i
; CHECK-NEXT:   br i1 %overwrite.i, label %flat.zero.i, label %flat.scale.i
; CHECK: flat.zero.i:                                      ; preds = %flat.i
; CHECK-NEXT:   %[[bytes:.+]] = mul nuw nsw i64 %[[n]], 16
; CHECK-NEXT:   call void @llvm.memset.p0i8.i64(i8* %"y'", i8 0, i64 %[[bytes]], i1 false)
; CHECK-NEXT:   br label %__enzyme_scale_or_zero_complex_double_64.exit
; CHECK: flat.scale.i:                                     ; preds = %flat.scale.i, %flat.i
; CHECK-NEXT:   %k.i = phi i64 [ 0, %flat.i ], [ %k.next.i, %flat.scale.i ]
; CHECK-NEXT:   %out.k.i = getelementptr inbounds [2 x double], [2 x double]* %[[out]], i64 %k.i
; CHECK-NEXT:   %[[kre:.+]] = getelementptr inbounds [2 x double], [2 x double]* %out.k.i, i32 0, i32 0
; CHECK-NEXT:   %[[kim:.+]] = getelementptr inbounds [2 x double], [2 x double]* %out.k.i, i32 0, i32 1
; CHECK-NEXT:   %[[re:.+]] = load double, double* %[[kre]], align 8
; CHECK-NEXT:   %[[im:.+]] = load double, double* %[[kim]], align 8
; CHECK-NEXT:   %[[rr:.+]] = fmul double %[[bre]], %[[re]]
; CHECK-NEXT:   %[[ii:.+]] = fmul double %[[bim]], %[[im]]
; CHECK-NEXT:   %scaled.k.re.i = fsub double %[[rr]], %[[ii]]
; CHECK-NEXT:   %[[ri:.+]] = fmul double %[[bre]], %[[im]]
; CHECK-NEXT:   %[[ir:.+]] = fmul double %[[bim]], %[[re]]
; CHECK-NEXT:   %scaled.k.im.i = fadd double %[[ri]], %[[ir]]
; CHECK-NEXT:   store double %scaled.k.re.i, double* %[[kre]], align 8
; CHECK-NEXT:   store double %scaled.k.im.i, double* %[[kim]], align 8
; CHECK-NEXT:   %k.next.i = add nuw nsw i64 %k.i, 1
; CHECK-NEXT:   %[[kend:.+]] = icmp eq i64 %k.next.i, %[[n]]
; CHECK-NEXT:   br i1 %[[kend]], label %__enzyme_scale_or_zero_complex_double_64.exit, label %flat.scale.i
; CHECK: row.i:                                            ; preds = %row.i, %col.i
; CHECK-NEXT:   %i.i = phi i64 [ 0, %col.i ], [ %i.next.i, %row.i ]
; CHECK-NEXT:   %[[idx:.+]] = add nuw nsw i64 %i.i, %col.offset.i
; CHECK-NEXT:   %out.i.i = getelementptr inbounds [2 x double], [2 x double]* %[[out]], i64 %[[idx]]
; CHECK-NEXT:   %[[ire:.+]] = getelementptr inbounds [2 x double], [2 x double]* %out.i.i, i32 0, i32 0
; CHECK-NEXT:   %[[iim:.+]] = getelementptr inbounds [2 x double], [2 x double]* %out.i.i, i32 0, i32 1
; CHECK-NEXT:   %[[re2:.+]] = load double, double* %[[ire]], align 8
; CHECK-NEXT:   %[[im2:.+]] = load double, double* %[[iim]], align 8
; CHECK-NEXT:   %[[rr2:.+]] = fmul double %[[bre]], %[[re2]]
; CHECK-NEXT:   %[[ii2:.+]] = fmul double %[[bim]], %[[im2]]
; CHECK-NEXT:   %scaled.re.i = fsub double %[[rr2]], %[[ii2]]
; CHECK-NEXT:   %[[ri2:.+]] = fmul double %[[bre]], %[[im2]]
; CHECK-NEXT:   %[[ir2:.+]] = fmul double %[[bim]], %[[re2]]
; CHECK-NEXT:   %scaled.im.i = fadd double %[[ri2]], %[[ir2]]
; CHECK-NEXT:   %[[sre:.+]] = select i1 %overwrite.i, double 0.000000e+00, double %scaled.re.i
; CHECK-NEXT:   %[[sim:.+]] = select i1 %overwrite.i, double 0.000000e+00, double %scaled.im.i
; CHECK-NEXT:   store double %[[sre]], double* %[[ire]], align 8
; CHECK-NEXT:   store double %[[sim]], double* %[[iim]], align 8
; CHECK: __enzyme_scale_or_zero_complex_double_64.exit:    ; preds = %invertentry, %flat.zero.i, %flat.scale.i, %col.end.i
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
