; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-activity-analysis" -activity-analysis-func=active_field -S -o /dev/null | FileCheck %s --check-prefix=ACTIVE

; A constant field can accompany an active pointer in an aggregate return.
; Its LLVM integer type does not establish inactivity: the same field can
; carry floating-point bits. Prove the actual returned value at this call.
; Keep the ODR linkage used by C++ container templates and a PHI that merges
; a formal argument with a literal zero. The activity check also ensures
; a field containing active floating-point bits remains active.
; CHECK: constant 3.000000
; ACTIVE: %bits = extractvalue { ptr, i64 } %r, 1: icv:0 ici:0

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@.str = private unnamed_addr constant [13 x i8] c"constant %f\0A\00"
declare i32 @printf(ptr, ...)
declare double @__enzyme_autodiff(ptr, ...)

define linkonce_odr dso_local { ptr, i64 } @container(ptr %p, i64 %n, i1 %c) noinline {
entry:
  br i1 %c, label %a, label %b
a:
  br label %done
b:
  br label %done
done:
  %size = phi i64 [ 0, %a ], [ %n, %b ]
  %r0 = insertvalue { ptr, i64 } poison, ptr %p, 0
  %r1 = insertvalue { ptr, i64 } %r0, i64 %size, 1
  ret { ptr, i64 } %r1
}

define double @constant_field(double %x) {
entry:
  %p = alloca double
  store double %x, ptr %p
  %c = fcmp ogt double %x, 0.000000e+00
  %r = call { ptr, i64 } @container(ptr %p, i64 0, i1 %c)
  %data = extractvalue { ptr, i64 } %r, 0
  %len = extractvalue { ptr, i64 } %r, 1
  %twice = mul i64 %len, 2
  %zero = bitcast i64 %twice to double
  %v = load double, ptr %data
  %square = fmul double %v, %v
  %out = fadd double %square, %zero
  ret double %out
}

define internal { ptr, i64 } @active_container(ptr %p, double %x) noinline {
entry:
  %bits = bitcast double %x to i64
  %r0 = insertvalue { ptr, i64 } poison, ptr %p, 0
  %r1 = insertvalue { ptr, i64 } %r0, i64 %bits, 1
  ret { ptr, i64 } %r1
}

define double @active_field(double %x) {
entry:
  %r = call { ptr, i64 } @active_container(ptr null, double %x)
  %bits = extractvalue { ptr, i64 } %r, 1
  %out = bitcast i64 %bits to double
  ret double %out
}

define i32 @main() {
entry:
  %constant = call double (ptr, ...) @__enzyme_autodiff(ptr @constant_field, double 1.500000e+00)
  call i32 (ptr, ...) @printf(ptr @.str, double %constant)
  ret i32 0
}
