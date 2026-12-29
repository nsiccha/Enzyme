; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-loose-types -passes="enzyme" -S | %lli - | FileCheck %s; fi

; One integer or vector holds a half and a float, or a float and a double, as
; clang passes small structs. It is used twice, so that its derivative is a sum.
; The sum added the bits of the float as two halves, or it ended the process
; with a failed assertion. Each function returns 2 * h * x for h = 2, x = 5.

; CHECK: integer 10.000 4.000
; CHECK-NEXT: vector 10.000 4.000
; CHECK-NEXT: shuffled 10.000 4.000
; CHECK-NEXT: twice 10.000 4.000
; CHECK-NEXT: wide 10.000 4.000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
%small = type { half, float }
%large = type { float, double }
@integer.name = private constant [8 x i8] c"integer\00"
@vector.name = private constant [7 x i8] c"vector\00"
@shuffled.name = private constant [9 x i8] c"shuffled\00"
@twice.name = private constant [6 x i8] c"twice\00"
@wide.name = private constant [5 x i8] c"wide\00"
@fmt = private constant [14 x i8] c"%s %.3f %.3f\0A\00"
@x = global [2 x %small] [%small { half 2.0, float 5.0 }, %small { half 3.0, float 7.0 }], align 16
@y = global %large { float 2.0, double 5.0 }, align 16

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define internal double @of_integer(i64 %v) noinline {
  %u = lshr i64 %v, 32
  %t = trunc i64 %u to i32
  %f = bitcast i32 %t to float
  %i = trunc i64 %v to i16
  %h = bitcast i16 %i to half
  %a = fpext half %h to double
  %b = fpext float %f to double
  %p = fmul double %a, %b
  ret double %p
}

define double @integer(ptr noalias %x) {
  %v = load i64, ptr %x, align 8, !enzyme_type !0
  %y = getelementptr %small, ptr %x, i64 1
  %w = load i64, ptr %y, align 8, !enzyme_type !0
  %i = trunc i64 %v to i16
  %c = icmp ne i16 %i, 0
  %u = select i1 %c, i64 %v, i64 %w
  %r = call double @of_integer(i64 %u)
  %s = call double @of_integer(i64 %u)
  %z = fadd double %r, %s
  ret double %z
}

define internal double @of_vector(<4 x half> %v) noinline {
  %h = extractelement <4 x half> %v, i64 0
  %s = shufflevector <4 x half> %v, <4 x half> poison, <2 x i32> <i32 2, i32 3>
  %f = bitcast <2 x half> %s to float
  %a = fpext half %h to double
  %b = fpext float %f to double
  %p = fmul double %a, %b
  ret double %p
}

define double @vector(ptr noalias %x) {
  %v = load <4 x half>, ptr %x, align 8, !enzyme_type !0
  %y = getelementptr %small, ptr %x, i64 1
  %w = load <4 x half>, ptr %y, align 8, !enzyme_type !0
  %h = extractelement <4 x half> %v, i64 0
  %c = fcmp ogt half %h, 0.0
  %u = select i1 %c, <4 x half> %v, <4 x half> %w
  %r = call double @of_vector(<4 x half> %u)
  %s = call double @of_vector(<4 x half> %u)
  %z = fadd double %r, %s
  ret double %z
}

define double @shuffled(ptr noalias %x) {
  %v = load <4 x half>, ptr %x, align 8, !enzyme_type !0
  %r = call double @of_vector(<4 x half> %v)
  %h = extractelement <4 x half> %v, i64 0
  %s = shufflevector <4 x half> poison, <4 x half> %v, <2 x i32> <i32 6, i32 7>
  %f = bitcast <2 x half> %s to float
  %a = fpext half %h to double
  %b = fpext float %f to double
  %p = fmul double %a, %b
  %z = fadd double %r, %p
  ret double %z
}

; One shuffle takes the float twice.
define double @twice(ptr noalias %x) {
  %v = load <4 x half>, ptr %x, align 8, !enzyme_type !0
  %h = extractelement <4 x half> %v, i64 0
  %s = shufflevector <4 x half> %v, <4 x half> poison, <4 x i32> <i32 2, i32 3, i32 2, i32 3>
  %f = bitcast <4 x half> %s to <2 x float>
  %a = fpext half %h to double
  %f0 = extractelement <2 x float> %f, i64 0
  %f1 = extractelement <2 x float> %f, i64 1
  %b = fpext float %f0 to double
  %c = fpext float %f1 to double
  %p = fmul double %a, %b
  %q = fmul double %a, %c
  %z = fadd double %p, %q
  ret double %z
}

define internal double @of_wide(i128 %v) noinline {
  %l = trunc i128 %v to i32
  %f = bitcast i32 %l to float
  %h = lshr i128 %v, 64
  %t = trunc i128 %h to i64
  %d = bitcast i64 %t to double
  %e = fpext float %f to double
  %p = fmul double %e, %d
  ret double %p
}

define double @wide(ptr noalias %x) {
  %v = load i128, ptr %x, align 16, !enzyme_type !4
  %r = call double @of_wide(i128 %v)
  %s = call double @of_wide(i128 %v)
  %z = fadd double %r, %s
  ret double %z
}

define i32 @main() {
  %d = alloca [2 x %small], align 16
  store [2 x %small] zeroinitializer, ptr %d
  call void (...) @__enzyme_autodiff(ptr @integer, metadata !"enzyme_dup", ptr @x, ptr %d)
  call void @print_small(ptr @integer.name, ptr %d)
  store [2 x %small] zeroinitializer, ptr %d
  call void (...) @__enzyme_autodiff(ptr @vector, metadata !"enzyme_dup", ptr @x, ptr %d)
  call void @print_small(ptr @vector.name, ptr %d)
  store [2 x %small] zeroinitializer, ptr %d
  call void (...) @__enzyme_autodiff(ptr @shuffled, metadata !"enzyme_dup", ptr @x, ptr %d)
  call void @print_small(ptr @shuffled.name, ptr %d)
  store [2 x %small] zeroinitializer, ptr %d
  call void (...) @__enzyme_autodiff(ptr @twice, metadata !"enzyme_dup", ptr @x, ptr %d)
  call void @print_small(ptr @twice.name, ptr %d)
  %e = alloca %large, align 16
  store %large zeroinitializer, ptr %e
  call void (...) @__enzyme_autodiff(ptr @wide, metadata !"enzyme_dup", ptr @y, ptr %e)
  %f = load float, ptr %e
  %a = fpext float %f to double
  %p = getelementptr %large, ptr %e, i64 0, i32 1
  %b = load double, ptr %p
  call i32 (ptr, ...) @printf(ptr @fmt, ptr @wide.name, double %a, double %b)
  ret i32 0
}

define void @print_small(ptr %name, ptr %d) {
  %h = load half, ptr %d
  %a = fpext half %h to double
  %p = getelementptr %small, ptr %d, i64 0, i32 1
  %f = load float, ptr %p
  %b = fpext float %f to double
  call i32 (ptr, ...) @printf(ptr @fmt, ptr %name, double %a, double %b)
  ret void
}

!0 = !{!"Unknown", i32 0, !1, i32 2, !2, i32 3, !2, i32 4, !3}
!1 = !{!"Float@half"}
!2 = !{!"Integer"}
!3 = !{!"Float@float"}
!4 = !{!"Unknown", i32 0, !3, i32 4, !2, i32 5, !2, i32 6, !2, i32 7, !2, i32 8, !5}
!5 = !{!"Float@double"}
