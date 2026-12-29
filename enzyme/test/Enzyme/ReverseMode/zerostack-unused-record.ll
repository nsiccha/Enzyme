; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; Julia moves the stack slot of a returned record to its garbage-collected heap
; and zeroes it with a call that is marked with !enzyme_zerostack. The call is
; erased together with the slot, so it is no use that keeps the slot. When it
; counted as one, the slot stayed, the address passed to @fill was erased, and
; the augmented call of @fill still took it ("Illegal replace ficticious phi").

declare noalias i8* @malloc(i64)

define internal void @zero_record(i8* nocapture writeonly %p, i8 %unused, i64 %size) #0 {
entry:
  %slot = bitcast i8* %p to i8**
  store i8* null, i8** %slot, align 8
  ret void
}

define internal void @fill({ i8*, double }* nocapture writeonly %out, double* nocapture readonly %x) #1 {
entry:
  %v = load double, double* %x, align 8
  %a = call noalias i8* @malloc(i64 8)
  %p = getelementptr inbounds { i8*, double }, { i8*, double }* %out, i64 0, i32 0
  store i8* %a, i8** %p, align 8
  %num = getelementptr inbounds { i8*, double }, { i8*, double }* %out, i64 0, i32 1
  store double %v, double* %num, align 8
  ret void
}

define internal double @callee(double* nocapture readonly %x) #1 {
entry:
  %m = call noalias i8* @malloc(i64 16)
  call void @zero_record(i8* %m, i8 0, i64 16), !enzyme_zerostack !0
  %rec = bitcast i8* %m to { i8*, double }*
  call void @fill({ i8*, double }* nocapture writeonly %rec, double* %x)
  %num = getelementptr inbounds { i8*, double }, { i8*, double }* %rec, i64 0, i32 1
  %ld = load double, double* %num, align 8
  ret double %ld
}

define double @outer(double* %x) {
entry:
  %m = call double @callee(double* %x)
  store double 0.000000e+00, double* %x, align 8
  ret double %m
}

declare void @__enzyme_autodiff(i8*, ...)

define void @test(double* %x, double* %dx) {
entry:
  call void (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double*)* @outer to i8*), metadata !"enzyme_dup", double* %x, double* %dx)
  ret void
}

attributes #0 = { noinline nounwind "enzyme_math"="enzyme_zerotype" }
attributes #1 = { noinline nounwind }

!0 = !{}

; Nothing reads the record in the forward pass, so it is not even allocated.
; CHECK: define internal { i8*, i8* } @augmented_callee(double* nocapture readonly %x, double* nocapture %"x'")
; CHECK-NOT: @malloc
; CHECK-NOT: @zero_record
; CHECK: call { i8*, i8* } @augmented_fill({ i8*, double }* {{.*}}undef, { i8*, double }* %"rec'ipc", double* %x, double* %"x'")
; CHECK-NOT: @zero_record
; CHECK: ret { i8*, i8* }

; The reverse pass has its shadow, zeroed, and still no record.
; CHECK: define internal void @diffecallee(double* nocapture readonly %x, double* nocapture %"x'", double %differeturn, { i8*, i8* } %tapeArg1)
; CHECK: %"m'mi" = call noalias nonnull dereferenceable(16) dereferenceable_or_null(16) i8* @malloc(i64 16)
; CHECK-NOT: @malloc
; CHECK: call void @zero_record(i8* %"m'mi", i8 0, i64 16)
; CHECK-NOT: @zero_record
; CHECK: call void @diffefill({ i8*, double }* {{.*}}undef, { i8*, double }* %"rec'ipc", double* %x, double* %"x'", { i8*, i8* } %tapeArg1)
