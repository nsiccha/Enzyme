; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Constant data overwrites a number: the derivative of the old number ends
; there, and the reverse pass zeroes the shadow of the number.
;  - In @overwritten the number lies behind an integer. The zero went to the
;    integer, and the derivative was 4.
;  - In @copied and @cleared the memory is inactive when the program runs: its
;    shadow is the memory itself, which must keep its data. The reverse pass
;    zeroed it.
; Each result is printed for one direction and then for two.

; CHECK: overwritten: 1 | 1 1
; CHECK-NEXT: copied: 13 | 13 13 | 11 7
; CHECK-NEXT: cleared: 6 | 6 6 | 11 0

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@table = private constant [2 x { i64, double }] [{ i64, double } { i64 1, double 5.0 }, { i64, double } { i64 2, double 7.0 }], align 16
@overwritten.text = private constant [25 x i8] c"overwritten: %g | %g %g\0A\00"
@copied.text = private constant [28 x i8] c"copied: %g | %g %g | %g %g\0A\00"
@cleared.text = private constant [29 x i8] c"cleared: %g | %g %g | %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1)
declare void @__enzyme_autodiff(...)

define internal void @take(ptr %s, ptr %t) noinline {
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %s, ptr align 8 %t, i64 16, i1 false)
  ret void
}

define double @overwritten(ptr %x) {
  %s = alloca { i64, double }, align 8
  store i64 3, ptr %s, align 8
  %v = getelementptr inbounds { i64, double }, ptr %s, i64 0, i32 1
  %a = load double, ptr %x, align 8
  store double %a, ptr %v, align 8
  %old = load double, ptr %v, align 8
  call void @take(ptr %s, ptr @table)
  %new = load double, ptr %v, align 8
  %n = load i64, ptr %s, align 8
  %nf = sitofp i64 %n to double
  %p = fmul double %new, 3.0
  %q = fadd double %old, %p
  %r = fadd double %q, %nf
  ret double %r
}

; y = table; r = x * y[1] + x * x; y[0] = 11
define double @copied(ptr %x, ptr %y) {
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %y, ptr align 8 @table, i64 32, i1 false)
  %r = call double @use(ptr %x, ptr %y)
  ret double %r
}

; the same with y = 0
define double @cleared(ptr %x, ptr %y) {
  call void @llvm.memset.p0.i64(ptr align 8 %y, i8 0, i64 32, i1 false)
  %r = call double @use(ptr %x, ptr %y)
  ret double %r
}

define internal double @use(ptr %x, ptr %y) noinline {
  %a = load double, ptr %x, align 8
  %n = load i64, ptr %y, align 8
  %y0 = getelementptr inbounds { i64, double }, ptr %y, i64 0, i32 1
  %y1 = getelementptr inbounds { i64, double }, ptr %y, i64 1, i32 1
  %b = load double, ptr %y1, align 8
  %p = fmul double %a, %b
  %q = fmul double %a, %a
  %r = fadd double %p, %q
  store double 11.0, ptr %y0, align 8
  ret double %r
}

define void @show(ptr %text, ptr %d, ptr %y) {
  %d1 = getelementptr double, ptr %d, i64 1
  %d2 = getelementptr double, ptr %d, i64 2
  %y0 = getelementptr { i64, double }, ptr %y, i64 0, i32 1
  %y1 = getelementptr { i64, double }, ptr %y, i64 1, i32 1
  %a = load double, ptr %d
  %b = load double, ptr %d1
  %c = load double, ptr %d2
  %e = load double, ptr %y0
  %f = load double, ptr %y1
  call i32 (ptr, ...) @printf(ptr %text, double %a, double %b, double %c, double %e, double %f)
  ret void
}

define i32 @main() {
  %x = alloca double
  store double 3.0, ptr %x
  %y = alloca [2 x { i64, double }]
  call void @llvm.memset.p0.i64(ptr %y, i8 0, i64 32, i1 false)
  %d = alloca [3 x double]
  %d1 = getelementptr double, ptr %d, i64 1
  %d2 = getelementptr double, ptr %d, i64 2

  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 24, i1 false)
  call void (...) @__enzyme_autodiff(ptr @overwritten, metadata !"enzyme_dup", ptr %x, ptr %d)
  call void (...) @__enzyme_autodiff(ptr @overwritten, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %d1, ptr %d2)
  call void @show(ptr @overwritten.text, ptr %d, ptr %y)

  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 24, i1 false)
  call void (...) @__enzyme_autodiff(ptr @copied, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %x, ptr %d, metadata !"enzyme_dup", ptr %y, ptr %y)
  call void (...) @__enzyme_autodiff(ptr @copied, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %d1, ptr %d2, metadata !"enzyme_dup", ptr %y, ptr %y, ptr %y)
  call void @show(ptr @copied.text, ptr %d, ptr %y)

  call void @llvm.memset.p0.i64(ptr %d, i8 0, i64 24, i1 false)
  call void (...) @__enzyme_autodiff(ptr @cleared, metadata !"enzyme_runtime_activity", metadata !"enzyme_dup", ptr %x, ptr %d, metadata !"enzyme_dup", ptr %y, ptr %y)
  call void (...) @__enzyme_autodiff(ptr @cleared, metadata !"enzyme_runtime_activity", metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %d1, ptr %d2, metadata !"enzyme_dup", ptr %y, ptr %y, ptr %y)
  call void @show(ptr @cleared.text, ptr %d, ptr %y)
  ret i32 0
}
