; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S 2>&1 | FileCheck %s; fi

; A double and a float overlap. The adjoints cannot be added as independent
; lanes of a single type.
define double @overlap(i64 %n) {
  %d = bitcast i64 %n to double
  %low = trunc i64 %n to i32
  %f = bitcast i32 %low to float
  %e = fpext float %f to double
  %r = fadd double %d, %e
  ret double %r
}

declare i64 @__enzyme_autodiff(...)

define i64 @test(i64 %n) {
  %dn = call i64 (...) @__enzyme_autodiff(ptr @overlap, metadata !"enzyme_out", i64 %n)
  ret i64 %dn
}

; CHECK: Cannot add derivatives of incompatible floating-point fields in integer argument 0 of overlap
; CHECK-SAME: Pass the fields as separate floating-point arguments
