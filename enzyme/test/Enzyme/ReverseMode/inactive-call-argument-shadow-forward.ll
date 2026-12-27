; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The call of @table is an inactive instruction that returns nothing. Its
; reverse frees the table, so it has an augmented primal, which gets the shadow
; of q. The shadow has to be loaded for it in split mode, too. This stopped with
; "Erased value with a use".
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal void @table(ptr noalias nocapture sret({ptr, i64}) %out, ptr nocapture readonly %q) {
entry:
  %np = getelementptr inbounds { double, i64 }, ptr %q, i64 0, i32 1
  %n = load i64, ptr %np, align 8
  %r = call ptr @malloc(i64 8)
  %n1 = add i64 %n, 1
  store i64 %n1, ptr %r, align 8
  store ptr %r, ptr %out, align 8
  ret void
}

define void @f(ptr %pp, ptr %out) {
entry:
  %s = alloca {ptr, i64}, align 8
  %q = load ptr, ptr %pp, align 8
  %q2 = load ptr, ptr %pp, align 8
  call void @table(ptr sret({ptr, i64}) %s, ptr %q)
  store ptr null, ptr %pp, align 8
  %t = load ptr, ptr %s, align 8
  %k = load i64, ptr %t, align 8
  %kf = sitofp i64 %k to double
  %v = load double, ptr %q2, align 8
  %m = fmul double %v, %kf
  %r = fmul double %m, %v
  store double %r, ptr %out, align 8
  ret void
}

declare void @__enzyme_autodiff(...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

define void @split(ptr %pp, ptr %dpp, ptr %y, ptr %dy) {
entry:
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %y, ptr %dy)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %y, ptr %dy, ptr %tape)
  ret void
}

define void @combined(ptr %pp, ptr %dpp, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %pp, ptr %dpp, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK: define internal ptr @augmented_f(
; CHECK: call {{.*}} @augmented_table(ptr {{.*}}, ptr %q, ptr %"q'{{.*}}")
; CHECK: define internal void @diffef{{.*}}(ptr {{.*}}%pp, ptr {{.*}}%"pp'", ptr {{.*}}%out, ptr {{.*}}%"out'")
; CHECK: call {{.*}} @augmented_table{{.*}}(ptr {{.*}}, ptr %q, ptr %"q'{{.*}}")
