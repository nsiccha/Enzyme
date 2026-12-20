; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -enzyme-lapack-copy=0 -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -enzyme-lapack-copy=0 -S | %lli; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-lapack-copy=0 -S | %lli; fi

; The same primal is differentiated with a private stack status pointer and
; with a status pointer that may overlap the constant matrix. Only the private
; request may reread the matrix in reverse. The original primal and derivative
; used by the other requests must retain their aliasing behavior.
; Numerical checks overwrite a matrix element through the status argument.

; A constant matrix is needed in reverse after an integer status write. The
; status argument is not declared noalias: only the private request proves it.
declare void @__enzyme_autodiff(...)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture)
define void @escape(ptr %p) noinline {
  store ptr %p, ptr @saved
  ret void
}
; This slot only holds inactive matrix/status storage, including across calls.
@saved = global ptr null, !enzyme_inactive !0
!0 = !{}

; CHECK-LABEL: define double @body(
; CHECK-SAME: ptr {{(nocapture )?writeonly( captures\(none\))?}} %status)
define double @body(ptr %a, ptr %x, ptr nocapture %status) {
  %y = alloca [2 x double], align 8
  %y1 = getelementptr double, ptr %y, i64 1
  store double 0.0, ptr %y
  store double 0.0, ptr %y1
  call void @cblas_dgemv(i32 102, i32 111, i32 2, i32 2, double 1.0, ptr %a, i32 2, ptr %x, i32 1, double 0.0, ptr %y, i32 1)
  store i64 0, ptr %status
  %v0 = load double, ptr %y
  %v1 = load double, ptr %y1
  %sum = fadd double %v0, %v1
  ret double %sum
}

; CHECK-LABEL: define void @private(
; CHECK: call void @diffebody.stackargs(
define void @private(ptr %a, ptr %x, ptr %dx) {
  %status = alloca i64, align 8
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  ret void
}

; Address calculations and lifetime markers still permit the same specialization.
; CHECK-LABEL: define void @private_gep(
; CHECK: call void @diffebody.stackargs(
define void @private_gep(ptr %a, ptr %x, ptr %dx) {
  %storage = alloca [2 x i64], align 8
  call void @llvm.lifetime.start.p0(i64 16, ptr %storage)
  %status = getelementptr i64, ptr %storage, i64 1
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  call void @llvm.lifetime.end.p0(i64 16, ptr %storage)
  ret void
}

; CHECK-LABEL: define void @external(
; CHECK: call void @diffebody(
define void @external(ptr %a, ptr %x, ptr %dx, ptr %status) {
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  ret void
}

; CHECK-LABEL: define void @duplicate(
; CHECK: call void @diffebody(
define void @duplicate(ptr %x, ptr %dx) {
  %a = alloca [4 x double], align 8
  %a1 = getelementptr double, ptr %a, i64 1
  %a2 = getelementptr double, ptr %a, i64 2
  %a3 = getelementptr double, ptr %a, i64 3
  store double 2.0, ptr %a
  store double 3.0, ptr %a1
  store double 5.0, ptr %a2
  store double 7.0, ptr %a3
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %a1)
  ret void
}

; CHECK-LABEL: define void @escaped(
; CHECK: call void @diffebody(
define void @escaped(ptr %a, ptr %x, ptr %dx) {
  %status = alloca i64, align 8
  call void @escape(ptr %status)
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  ret void
}

; CHECK-LABEL: define void @stored(
; CHECK: call void @diffebody(
define void @stored(ptr %a, ptr %x, ptr %dx) {
  %status = alloca i64, align 8
  store ptr %status, ptr @saved
  call void (...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_const", ptr %a, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  ret void
}

; Even a stack allocation used only by this request cannot be specialized if
; the callee captures it. On a later iteration another argument can reach it.
define double @capturing_body(ptr %a, ptr %x, ptr %status) {
  %v = call double @body(ptr %a, ptr %x, ptr %status)
  store ptr %status, ptr @saved
  ret double %v
}

; CHECK-LABEL: define void @captured_twice(
; CHECK: call void @diffecapturing_body(
define void @captured_twice(ptr %a, ptr %x, ptr %dx) {
entry:
  %status = alloca [4 x double], align 8
  %s1 = getelementptr double, ptr %status, i64 1
  %s2 = getelementptr double, ptr %status, i64 2
  %s3 = getelementptr double, ptr %status, i64 3
  store double 3.0, ptr %s1
  store double 5.0, ptr %s2
  store double 7.0, ptr %s3
  store ptr %a, ptr @saved
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  store double 2.0, ptr %status
  %matrix = load ptr, ptr @saved
  call void (...) @__enzyme_autodiff(ptr @capturing_body, metadata !"enzyme_const", ptr %matrix, ptr %x, ptr %dx, metadata !"enzyme_const", ptr %status)
  %next = add i32 %i, 1
  %done = icmp eq i32 %next, 2
  br i1 %done, label %exit, label %loop
exit:
  ret void
}

; CHECK-LABEL: define internal void @diffebody.stackargs(
; CHECK-SAME: ptr noalias {{.*}}%status
; CHECK-NOT: @malloc
; CHECK: call void @cblas_dgemv(i32 102, i32 112, {{.*}}ptr %a,
; CHECK-NOT: @malloc
; CHECK: ret void
; CHECK-LABEL: define internal void @diffebody(
; CHECK: %[[CACHE:.*]] = tail call {{.*}}ptr @malloc(i32 32)
; CHECK: call void @cblas_dgemv(i32 102, i32 112, {{.*}}ptr %[[CACHE]],
; CHECK: ret void

; MCJIT also resolves the general scaling branch of the vector helper.
; With beta zero that branch must never run.
declare void @llvm.trap()
define void @cblas_dscal(i32 %n, double %alpha, ptr %x, i32 %incx) noinline {
  call void @llvm.trap()
  unreachable
}

; A small reference BLAS implementation keeps this test executable without an
; external BLAS library. These requests only use a 2 by 2 column-major matrix.
define void @cblas_dgemv(i32 %layout, i32 %trans, i32 %m, i32 %n, double %alpha, ptr %a, i32 %lda, ptr %x, i32 %incx, double %beta, ptr %y, i32 %incy) noinline {
  %a1 = getelementptr double, ptr %a, i64 1
  %a2 = getelementptr double, ptr %a, i64 2
  %a3 = getelementptr double, ptr %a, i64 3
  %x1 = getelementptr double, ptr %x, i64 1
  %y1 = getelementptr double, ptr %y, i64 1
  %a00 = load double, ptr %a
  %a10 = load double, ptr %a1
  %a01 = load double, ptr %a2
  %a11 = load double, ptr %a3
  %x0v = load double, ptr %x
  %x1v = load double, ptr %x1
  %y0v = load double, ptr %y
  %y1v = load double, ptr %y1
  %transpose = icmp eq i32 %trans, 112
  %b01 = select i1 %transpose, double %a10, double %a01
  %b10 = select i1 %transpose, double %a01, double %a10
  %p00 = fmul double %a00, %x0v
  %p01 = fmul double %b01, %x1v
  %p10 = fmul double %b10, %x0v
  %p11 = fmul double %a11, %x1v
  %s0 = fadd double %p00, %p01
  %s1 = fadd double %p10, %p11
  %r0 = fmul double %alpha, %s0
  %r1 = fmul double %alpha, %s1
  %q0 = fmul double %beta, %y0v
  %q1 = fmul double %beta, %y1v
  %v0 = fadd double %r0, %q0
  %v1 = fadd double %r1, %q1
  store double %v0, ptr %y
  store double %v1, ptr %y1
  ret void
}

define i1 @check(ptr %dx, double %first, double %second) {
  %dx1 = getelementptr double, ptr %dx, i64 1
  %v0 = load double, ptr %dx
  %v1 = load double, ptr %dx1
  %ok0 = fcmp oeq double %v0, %first
  %ok1 = fcmp oeq double %v1, %second
  %ok = and i1 %ok0, %ok1
  store double 0.0, ptr %dx
  store double 0.0, ptr %dx1
  ret i1 %ok
}

define i32 @main() {
  %a = alloca [4 x double], align 8
  %x = alloca [2 x double], align 8
  %dx = alloca [2 x double], align 8
  store [4 x double] [double 2.0, double 3.0, double 5.0, double 7.0], ptr %a
  store [2 x double] [double 11.0, double 13.0], ptr %x
  store [2 x double] zeroinitializer, ptr %dx
  call void @private(ptr %a, ptr %x, ptr %dx)
  %ok0 = call i1 @check(ptr %dx, double 5.0, double 12.0)
  call void @private_gep(ptr %a, ptr %x, ptr %dx)
  %ok_gep = call i1 @check(ptr %dx, double 5.0, double 12.0)
  call void @external(ptr %a, ptr %x, ptr %dx, ptr %a)
  %ok1 = call i1 @check(ptr %dx, double 5.0, double 12.0)
  %overwritten = load double, ptr %a
  %changed = fcmp oeq double %overwritten, 0.0
  call void @duplicate(ptr %x, ptr %dx)
  %ok2 = call i1 @check(ptr %dx, double 5.0, double 12.0)
  store double 2.0, ptr %a
  call void @escaped(ptr %a, ptr %x, ptr %dx)
  %ok3 = call i1 @check(ptr %dx, double 5.0, double 12.0)
  call void @stored(ptr %a, ptr %x, ptr %dx)
  %ok4 = call i1 @check(ptr %dx, double 5.0, double 12.0)
  call void @captured_twice(ptr %a, ptr %x, ptr %dx)
  %ok5 = call i1 @check(ptr %dx, double 10.0, double 24.0)
  %pass0 = and i1 %ok0, %ok1
  %pass1 = and i1 %ok2, %ok3
  %pass2 = and i1 %ok4, %ok5
  %pass3 = and i1 %pass0, %pass1
  %pass4 = and i1 %pass2, %changed
  %pass5 = and i1 %pass3, %pass4
  %pass = and i1 %pass5, %ok_gep
  %rc = select i1 %pass, i32 0, i32 1
  ret i32 %rc
}
