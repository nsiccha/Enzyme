; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=WARN; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=unboxed_square -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE

; A Julia union return is { box pointer, type index }. The box pointer is null
; on every path that leaves the value unboxed in the caller's buffer, and the
; caller selects between the box and that buffer. Proving the null box constant
; leaves that select with a constant pointer beside active data, which has no
; shadow (Julia raises EnzymeRuntimeActivityError there), so the pointer field
; stays active. The type index is still proven constant.
; CHECK: unboxed 3.000000
; WARN-NOT: {{const val: +%box}}
; ACTIVE: %box = extractvalue { ptr, i8 } %u, 0: icv:0
; ACTIVE: %tag = extractvalue { ptr, i8 } %u, 1: icv:1

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [12 x i8] c"unboxed %f\0A\00"
declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(ptr, ...)

define internal { ptr, i8 } @union_result(ptr %buf, double %x, i1 %c) noinline {
entry:
  br i1 %c, label %same, label %negated
same:
  store double %x, ptr %buf
  %u0 = insertvalue { ptr, i8 } undef, ptr null, 0
  %u1 = insertvalue { ptr, i8 } %u0, i8 1, 1
  ret { ptr, i8 } %u1
negated:
  %neg = fneg double %x
  store double %neg, ptr %buf
  ret { ptr, i8 } { ptr null, i8 1 }
}

define double @unboxed_square(double %x) {
entry:
  %buf = alloca double
  %c = fcmp ogt double %x, 0.000000e+00
  %u = call { ptr, i8 } @union_result(ptr %buf, double %x, i1 %c)
  %box = extractvalue { ptr, i8 } %u, 0
  %tag = extractvalue { ptr, i8 } %u, 1
  %boxbit = and i8 %tag, -128
  %isbox = icmp ne i8 %boxbit, 0
  %slot = select i1 %isbox, ptr %box, ptr %buf
  %v = load double, ptr %slot
  %square = fmul double %v, %v
  ret double %square
}

define i32 @main() {
entry:
  %d = call double (ptr, ...) @__enzyme_autodiff(ptr @unboxed_square, double 1.500000e+00)
  call i32 (ptr, ...) @printf(ptr @.str, double %d)
  ret i32 0
}
