; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The shadow of an allocation in a loop whose pointer @value loads, so that the
; forward pass needs the shadow, too. The reverse pass adds to the number in the
; shadow, so it must be zero wherever it is allocated.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)
declare void @free(ptr)

define internal double @value(ptr %n) noinline {
  %v = load double, ptr %n, align 8
  %p = getelementptr inbounds { double, ptr }, ptr %n, i64 0, i32 1
  %q = load ptr, ptr %p, align 8
  %w = load double, ptr %q, align 8
  %r = fmul double %v, %w
  ret double %r
}

define void @f(ptr %x, ptr %out) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %j, %loop ]
  %s = phi double [ 0.0, %entry ], [ %t, %loop ]
  %a = getelementptr inbounds double, ptr %x, i64 %i
  %v = load double, ptr %a, align 8
  %m = call ptr @malloc(i64 16)
  store double %v, ptr %m, align 8
  %p = getelementptr inbounds { double, ptr }, ptr %m, i64 0, i32 1
  store ptr %x, ptr %p, align 8
  %u = call double @value(ptr %m)
  call void @free(ptr %m)
  %t = fadd double %s, %u
  %j = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %j, 2
  br i1 %c, label %exit, label %loop

exit:
  store double %t, ptr %out, align 8
  ret void
}

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @split(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout, ptr %tape)
  ret void
}

define void @combined(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK: define internal ptr @augmented_f(
; CHECK: %"m'mi" = call {{.*}}ptr @malloc(i64 16)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"m'mi", i8 0, i64 16, i1 false)

; CHECK: define internal void @diffef(ptr %x, ptr %"x'", ptr {{.*}}%out, ptr {{.*}}%"out'", ptr {{.*}}%tapeArg)
; CHECK: %"m'mi" = call {{.*}}ptr @malloc(i64 16)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"m'mi", i8 0, i64 16, i1 false)

; CHECK: define internal void @diffef{{.*}}(ptr %x, ptr %"x'", ptr {{.*}}%out, ptr {{.*}}%"out'")
; CHECK: %"m'mi" = call {{.*}}ptr @malloc(i64 16)
; CHECK-NEXT: call void @llvm.memset.p0.i64(ptr {{.*}}%"m'mi", i8 0, i64 16, i1 false)
