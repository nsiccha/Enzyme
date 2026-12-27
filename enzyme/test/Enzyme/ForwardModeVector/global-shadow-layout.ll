; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s; fi

; A program can give a global a shadow with an arbitrary name. A declaration
; in the current file is enough to tell that it has room for only one lane.
@factors = external global [2 x double], !enzyme_shadow !{ptr @custom}
@custom = external global [2 x double]

define double @scale(double %x, i64 %i) {
  %p = getelementptr [2 x double], ptr @factors, i64 0, i64 %i
  %v = load double, ptr %p
  %product = fmul double %v, %x
  ret double %product
}

declare {double, double} @__enzyme_fwddiff(ptr, ...)

define {double, double} @derivative(double %x, i64 %i) {
  %d = call {double, double} (ptr, ...) @__enzyme_fwddiff(ptr @scale, metadata !"enzyme_width", i64 2, double %x, double 1.0, double 2.0, i64 %i)
  ret {double, double} %d
}

; CHECK: The shadow of global variable "factors" has width 1, but this derivative needs width 2
