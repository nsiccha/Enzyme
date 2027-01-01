; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-runtime-error -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=ERROR; fi

; Intrinsics without a derivative whose results have a shadow. The code that reports
; them goes in front of the placeholder of that shadow, so the placeholder has to be
; there still. The compiler crashed here.

define double @swap_halves(double %x) {
entry:
  %bits = bitcast double %x to i64
  %swapped = call i64 @llvm.fshl.i64(i64 %bits, i64 %bits, i64 32)
  %r = bitcast i64 %swapped to double
  ret double %r
}

define double @canonical(double %x) {
entry:
  %r = call double @llvm.canonicalize.f64(double %x)
  ret double %r
}

define double @dswap_halves(double %x) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @swap_halves, double %x, double 1.0)
  ret double %r
}

define double @dcanonical(double %x) {
entry:
  %r = call double (...) @__enzyme_fwddiff(ptr @canonical, double %x, double 1.0)
  ret double %r
}

declare i64 @llvm.fshl.i64(i64, i64, i64)
declare double @llvm.canonicalize.f64(double)
declare double @__enzyme_fwddiff(...)

; CHECK: define internal double @fwddiffeswap_halves(
; CHECK:   call i32 @puts(
; CHECK-NEXT:   call void @exit(i32 1)
; CHECK:   ret double

; CHECK: define internal double @fwddiffecanonical(
; CHECK:   call i32 @puts(
; CHECK-NEXT:   call void @exit(i32 1)
; CHECK:   ret double

; ERROR: cannot handle (forward) unknown intrinsic
; ERROR-NEXT: llvm.fshl
