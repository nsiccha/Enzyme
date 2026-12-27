; RUN: if [ %llvmver -ge 15 ]; then split-file %s %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t/reverse.ll %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o %t/r.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then llvm-link %t/r.ll %t/forward.ll %t/data.ll -S -o %t/rf.ll && FileCheck %s --check-prefix=LINK < %t/rf.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then not %opt < %t/rf.ll %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t/forward.ll %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o %t/f.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then llvm-link %t/data.ll %t/f.ll %t/reverse.ll -S -o %t/fr.ll && FileCheck %s --check-prefix=LINK < %t/fr.ll; fi
; RUN: if [ %llvmver -ge 15 ]; then not %opt < %t/fr.ll %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -disable-output 2>&1 | FileCheck %s; fi

; Run Enzyme before and after the link in both orders. The definition
; replaces the declaration, including its metadata. The common shadow
; survives. Its name alone must not count as a user seed.
; LINK: @factors_shadow = common global [2 x double] zeroinitializer, {{.*}}!enzyme_generated_shadow
; CHECK: Forward and Reverse share the shadow of global variable "factors" at width 1 in a program also using width 2

;--- data.ll
@factors = global [2 x double] [double 1.000000e+01, double 2.000000e+00]

;--- reverse.ll
@factors = external global [2 x double]

define double @read_first(double %x, i64 %i) {
  %p = getelementptr [2 x double], ptr @factors, i64 0, i64 %i
  %v = load double, ptr %p
  %product = fmul double %v, %x
  ret double %product
}
declare double @__enzyme_autodiff(ptr, ...)

define double @reverse(double %x, i64 %i) {
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @read_first, double %x, i64 %i)
  ret double %d
}

;--- forward.ll
@factors = external global [2 x double]

define double @read_second(double %x, i64 %i) {
  %p = getelementptr [2 x double], ptr @factors, i64 0, i64 %i
  %v = load double, ptr %p
  %product = fmul double %v, %x
  ret double %product
}

declare double @__enzyme_fwddiff(ptr, ...)
declare {double, double} @__enzyme_fwddiff2(ptr, ...)

define double @forward(double %x, i64 %i) {
  %wide = call {double, double} (ptr, ...) @__enzyme_fwddiff2(ptr @read_second, metadata !"enzyme_width", i64 2, double %x, double 1.0, double 2.0, i64 %i)
  %scalar = call double (ptr, ...) @__enzyme_fwddiff(ptr @read_second, double %x, double 1.0, i64 %i)
  ret double %scalar
}
