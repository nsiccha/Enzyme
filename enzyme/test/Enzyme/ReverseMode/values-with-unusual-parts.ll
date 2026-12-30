; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Values whose numbers have several types, or do not lie where the type of the
; value has them. Each derivative is printed for one direction and then for two.
; The derivative was wrong without an error, or the process ended with a failed
; assertion. In @floats_in_doubles all adjoints are kept in doubles. The shadows
; of the packed structs start at 1, to which the derivative is added.
; @halves_of_a_double moves the halves apart. The lower one of the derivative
; 1 + 2^-21 has the bits of the float -0.0, which 0.0 + -0.0 would lose. The
; shadow starts at -1 to show it.

; CHECK: floats_in_doubles: 8 12 | 8 12 | 8 12
; CHECK-NEXT: array_in_struct: 3 5 7 | 3 5 7 | 3 5 7
; CHECK-NEXT: second_vector: 0 0 10 14 7 | 0 0 10 14 7 | 0 0 10 14 7
; CHECK-NEXT: unknown_number: 3 5 | 3 5 | 3 5
; CHECK-NEXT: halves_and_float: 3 7 5 | 3 7 5 | 3 7 5
; CHECK-NEXT: floats_in_a_double: 20 42 | 20 42 | 20 42
; CHECK-NEXT: moved_double: 8 | 8 | 8
; CHECK-NEXT: part_and_float: 8 0 0 | 8 0 0 | 8 0 0
; CHECK-NEXT: part_and_double: 8 0 | 8 0 | 8 0
; CHECK-NEXT: packed_in_integer: 9 | 9 | 9
; CHECK-NEXT: packed_struct: 4 6 | 4 6 | 4 6
; CHECK-NEXT: halves_of_a_double: 8 7 4.76837e-07 | 8 7 4.76837e-07 | 8 7 4.76837e-07

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@number = private constant [4 x i8] c" %g\00"
@bar = private constant [3 x i8] c" |\00"
@line = private constant [2 x i8] c"\0A\00"
declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define internal double @two_floats(double %e) noinline {
  %b = bitcast double %e to <2 x float>
  %a = extractelement <2 x float> %b, i64 0
  %c = extractelement <2 x float> %b, i64 1
  %ad = fpext float %a to double
  %cd = fpext float %c to double
  %p = fmul double %ad, 10.0
  %q = fmul double %cd, 21.0
  %r = fadd double %p, %q
  ret double %r
}

@floats_in_doubles.name = private constant [19 x i8] c"floats_in_doubles:\00"
@floats_in_doubles.x = global <2 x float> <float 2.0, float 3.0>, align 16
@floats_in_doubles.a = global <2 x float> zeroinitializer, align 16
@floats_in_doubles.b = global <2 x float> zeroinitializer, align 16
@floats_in_doubles.c = global <2 x float> zeroinitializer, align 16

define double @floats_in_doubles(ptr noalias %x) {
  %l = load <2 x float>, ptr %x, align 8
  %v = fmul <2 x float> %l, %l
  %d = fpext <2 x float> %v to <2 x double>
  %e = fpext <2 x float> %v to <2 x double>
  %s = fadd <2 x double> %d, %e
  %a = extractelement <2 x double> %s, i64 0
  %b = extractelement <2 x double> %s, i64 1
  %r = fadd double %a, %b
  ret double %r
}

define void @floats_in_doubles.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  ret void
}

define void @floats_in_doubles.test() {
  call void (...) @__enzyme_autodiff(ptr @floats_in_doubles, metadata !"enzyme_dup", ptr @floats_in_doubles.x, ptr @floats_in_doubles.a)
  call void (...) @__enzyme_autodiff(ptr @floats_in_doubles, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @floats_in_doubles.x, ptr @floats_in_doubles.b, ptr @floats_in_doubles.c)
  call i32 (ptr, ...) @printf(ptr @floats_in_doubles.name)
  call void @floats_in_doubles.show(ptr @floats_in_doubles.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @floats_in_doubles.show(ptr @floats_in_doubles.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @floats_in_doubles.show(ptr @floats_in_doubles.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@array_in_struct.name = private constant [17 x i8] c"array_in_struct:\00"
@array_in_struct.x = global { [2 x float], double } { [2 x float] [float 2.0, float 3.0], double 4.0 }, align 16
@array_in_struct.a = global { [2 x float], double } zeroinitializer, align 16
@array_in_struct.b = global { [2 x float], double } zeroinitializer, align 16
@array_in_struct.c = global { [2 x float], double } zeroinitializer, align 16

define double @array_in_struct(ptr noalias %x) {
  %v = load { [2 x float], double }, ptr %x, align 8
  %a = extractvalue { [2 x float], double } %v, 0, 0
  %b = extractvalue { [2 x float], double } %v, 0, 1
  %c = extractvalue { [2 x float], double } %v, 1
  %ad = fpext float %a to double
  %bd = fpext float %b to double
  %p = fmul double %ad, 3.0
  %q = fmul double %bd, 5.0
  %u = fmul double %c, 7.0
  %s = fadd double %p, %q
  %r = fadd double %s, %u
  ret double %r
}

define void @array_in_struct.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  %p2 = getelementptr i8, ptr %d, i64 8
  %n2 = load double, ptr %p2
  call i32 (ptr, ...) @printf(ptr @number, double %n2)
  ret void
}

define void @array_in_struct.test() {
  call void (...) @__enzyme_autodiff(ptr @array_in_struct, metadata !"enzyme_dup", ptr @array_in_struct.x, ptr @array_in_struct.a)
  call void (...) @__enzyme_autodiff(ptr @array_in_struct, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @array_in_struct.x, ptr @array_in_struct.b, ptr @array_in_struct.c)
  call i32 (ptr, ...) @printf(ptr @array_in_struct.name)
  call void @array_in_struct.show(ptr @array_in_struct.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @array_in_struct.show(ptr @array_in_struct.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @array_in_struct.show(ptr @array_in_struct.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@second_vector.name = private constant [15 x i8] c"second_vector:\00"
@second_vector.x = global { { <2 x float>, <2 x float> }, double } { { <2 x float>, <2 x float> } { <2 x float> <float 2.0, float 3.0>, <2 x float> <float 5.0, float 7.0> }, double 4.0 }, align 16
@second_vector.a = global { { <2 x float>, <2 x float> }, double } zeroinitializer, align 16
@second_vector.b = global { { <2 x float>, <2 x float> }, double } zeroinitializer, align 16
@second_vector.c = global { { <2 x float>, <2 x float> }, double } zeroinitializer, align 16

define double @second_vector(ptr noalias %x) {
  %v = load { { <2 x float>, <2 x float> }, double }, ptr %x, align 8
  %b = extractvalue { { <2 x float>, <2 x float> }, double } %v, 0, 1
  %b2 = extractvalue { { <2 x float>, <2 x float> }, double } %v, 0, 1
  %c = extractvalue { { <2 x float>, <2 x float> }, double } %v, 1
  %m = fmul <2 x float> %b, %b2
  %m0 = extractelement <2 x float> %m, i64 0
  %m1 = extractelement <2 x float> %m, i64 1
  %ad = fpext float %m0 to double
  %bd = fpext float %m1 to double
  %u = fmul double %c, 7.0
  %s = fadd double %ad, %bd
  %r = fadd double %s, %u
  ret double %r
}

define void @second_vector.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  %p2 = getelementptr i8, ptr %d, i64 8
  %n2 = load float, ptr %p2
  %d2 = fpext float %n2 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d2)
  %p3 = getelementptr i8, ptr %d, i64 12
  %n3 = load float, ptr %p3
  %d3 = fpext float %n3 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d3)
  %p4 = getelementptr i8, ptr %d, i64 16
  %n4 = load double, ptr %p4
  call i32 (ptr, ...) @printf(ptr @number, double %n4)
  ret void
}

define void @second_vector.test() {
  call void (...) @__enzyme_autodiff(ptr @second_vector, metadata !"enzyme_dup", ptr @second_vector.x, ptr @second_vector.a)
  call void (...) @__enzyme_autodiff(ptr @second_vector, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @second_vector.x, ptr @second_vector.b, ptr @second_vector.c)
  call i32 (ptr, ...) @printf(ptr @second_vector.name)
  call void @second_vector.show(ptr @second_vector.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @second_vector.show(ptr @second_vector.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @second_vector.show(ptr @second_vector.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@unknown_number.name = private constant [16 x i8] c"unknown_number:\00"
@unknown_number.x = global { half, float } { half 2.0, float 5.0 }, align 16
@unknown_number.a = global { half, float } zeroinitializer, align 16
@unknown_number.b = global { half, float } zeroinitializer, align 16
@unknown_number.c = global { half, float } zeroinitializer, align 16

define double @unknown_number(ptr noalias %x) {
  %l = load <2 x float>, ptr %x, align 8
  %v = shufflevector <2 x float> %l, <2 x float> poison, <2 x i32> <i32 0, i32 1>
  %b = bitcast <2 x float> %v to i64
  %i = trunc i64 %b to i16
  %h = bitcast i16 %i to half
  %u = lshr i64 %b, 32
  %t = trunc i64 %u to i32
  %g = bitcast i32 %t to float
  %hd = fpext half %h to double
  %gd = fpext float %g to double
  %p = fmul double %hd, 3.0
  %q = fmul double %gd, 5.0
  %r = fadd double %p, %q
  ret double %r
}

define void @unknown_number.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load half, ptr %p0
  %d0 = fpext half %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  ret void
}

define void @unknown_number.test() {
  call void (...) @__enzyme_autodiff(ptr @unknown_number, metadata !"enzyme_dup", ptr @unknown_number.x, ptr @unknown_number.a)
  call void (...) @__enzyme_autodiff(ptr @unknown_number, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @unknown_number.x, ptr @unknown_number.b, ptr @unknown_number.c)
  call i32 (ptr, ...) @printf(ptr @unknown_number.name)
  call void @unknown_number.show(ptr @unknown_number.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @unknown_number.show(ptr @unknown_number.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @unknown_number.show(ptr @unknown_number.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@halves_and_float.name = private constant [18 x i8] c"halves_and_float:\00"
@halves_and_float.x = global <{ half, half, float }> <{ half 0xH3D00, half 0xH4100, float 0.25 }>, align 16
@halves_and_float.a = global <{ half, half, float }> zeroinitializer, align 16
@halves_and_float.b = global <{ half, half, float }> zeroinitializer, align 16
@halves_and_float.c = global <{ half, half, float }> zeroinitializer, align 16

define double @halves_and_float(ptr noalias %x) {
  %v = load i64, ptr %x, align 8
  %i = trunc i64 %v to i16
  %h = bitcast i16 %i to half
  %f = bitcast i64 %v to <2 x float>
  %g = extractelement <2 x float> %f, i64 1
  %s = lshr i64 %v, 16
  %t = trunc i64 %s to i16
  %k = bitcast i16 %t to <1 x half>
  %l = extractelement <1 x half> %k, i64 0
  %hd = fpext half %h to double
  %gd = fpext float %g to double
  %ld = fpext half %l to double
  %p = fmul double %hd, 3.0
  %q = fmul double %gd, 5.0
  %u = fmul double %ld, 7.0
  %a = fadd double %p, %q
  %r = fadd double %a, %u
  ret double %r
}

define void @halves_and_float.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load half, ptr %p0
  %d0 = fpext half %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 2
  %n1 = load half, ptr %p1
  %d1 = fpext half %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  %p2 = getelementptr i8, ptr %d, i64 4
  %n2 = load float, ptr %p2
  %d2 = fpext float %n2 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d2)
  ret void
}

define void @halves_and_float.test() {
  call void (...) @__enzyme_autodiff(ptr @halves_and_float, metadata !"enzyme_dup", ptr @halves_and_float.x, ptr @halves_and_float.a)
  call void (...) @__enzyme_autodiff(ptr @halves_and_float, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @halves_and_float.x, ptr @halves_and_float.b, ptr @halves_and_float.c)
  call i32 (ptr, ...) @printf(ptr @halves_and_float.name)
  call void @halves_and_float.show(ptr @halves_and_float.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @halves_and_float.show(ptr @halves_and_float.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @halves_and_float.show(ptr @halves_and_float.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@floats_in_a_double.name = private constant [20 x i8] c"floats_in_a_double:\00"
@floats_in_a_double.x = global { float, float, double } { float 2.0, float 3.0, double 1.0 }, align 16
@floats_in_a_double.a = global { float, float, double } zeroinitializer, align 16
@floats_in_a_double.b = global { float, float, double } zeroinitializer, align 16
@floats_in_a_double.c = global { float, float, double } zeroinitializer, align 16

define double @floats_in_a_double(ptr noalias %x) {
  %v = load <2 x double>, ptr %x, align 8
  %e = extractelement <2 x double> %v, i64 0
  %a = call double @two_floats(double %e)
  %b = call double @two_floats(double %e)
  %r = fadd double %a, %b
  ret double %r
}

define void @floats_in_a_double.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  ret void
}

define void @floats_in_a_double.test() {
  call void (...) @__enzyme_autodiff(ptr @floats_in_a_double, metadata !"enzyme_dup", ptr @floats_in_a_double.x, ptr @floats_in_a_double.a)
  call void (...) @__enzyme_autodiff(ptr @floats_in_a_double, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @floats_in_a_double.x, ptr @floats_in_a_double.b, ptr @floats_in_a_double.c)
  call i32 (ptr, ...) @printf(ptr @floats_in_a_double.name)
  call void @floats_in_a_double.show(ptr @floats_in_a_double.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @floats_in_a_double.show(ptr @floats_in_a_double.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @floats_in_a_double.show(ptr @floats_in_a_double.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@moved_double.name = private constant [14 x i8] c"moved_double:\00"
@moved_double.x = global { double, i64 } { double 1.5, i64 4 }, align 16
@moved_double.a = global { double, i64 } zeroinitializer, align 16
@moved_double.b = global { double, i64 } zeroinitializer, align 16
@moved_double.c = global { double, i64 } zeroinitializer, align 16

define double @moved_double(ptr noalias %x) {
  %m = alloca [16 x i8], align 16
  %n = alloca [16 x i8], align 16
  %v = load <4 x i32>, ptr %x, align 8
  %s = shufflevector <4 x i32> %v, <4 x i32> poison, <4 x i32> <i32 undef, i32 0, i32 1, i32 2>
  %w = bitcast <4 x i32> %s to <2 x i64>
  store <2 x i64> %w, ptr %m, align 16
  store <2 x i64> %w, ptr %n, align 16
  %p = getelementptr i8, ptr %m, i64 4
  %q = getelementptr i8, ptr %n, i64 4
  %a = load double, ptr %p, align 1
  %b = load double, ptr %q, align 1
  %c = fmul double %a, 3.0
  %d = fmul double %b, 5.0
  %r = fadd double %c, %d
  ret double %r
}

define void @moved_double.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load double, ptr %p0
  call i32 (ptr, ...) @printf(ptr @number, double %n0)
  ret void
}

define void @moved_double.test() {
  call void (...) @__enzyme_autodiff(ptr @moved_double, metadata !"enzyme_dup", ptr @moved_double.x, ptr @moved_double.a)
  call void (...) @__enzyme_autodiff(ptr @moved_double, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @moved_double.x, ptr @moved_double.b, ptr @moved_double.c)
  call i32 (ptr, ...) @printf(ptr @moved_double.name)
  call void @moved_double.show(ptr @moved_double.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @moved_double.show(ptr @moved_double.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @moved_double.show(ptr @moved_double.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@part_and_float.name = private constant [16 x i8] c"part_and_float:\00"
@part_and_float.x = global { float, float, double } { float 2.0, float 3.0, double 1.0 }, align 16
@part_and_float.a = global { float, float, double } zeroinitializer, align 16
@part_and_float.b = global { float, float, double } zeroinitializer, align 16
@part_and_float.c = global { float, float, double } zeroinitializer, align 16

define double @part_and_float(ptr noalias %x) {
  %m = alloca [16 x i8], align 16
  %n = alloca [16 x i8], align 16
  %v = load <4 x i32>, ptr %x, align 16, !enzyme_type !0
  %s = shufflevector <4 x i32> %v, <4 x i32> poison, <4 x i32> <i32 2, i32 0, i32 1, i32 0>
  store <4 x i32> %s, ptr %m, align 16
  store <4 x i32> %s, ptr %n, align 16
  %p = getelementptr i8, ptr %m, i64 4
  %q = getelementptr i8, ptr %n, i64 4
  %a = load float, ptr %p, align 4
  %b = load float, ptr %q, align 4
  %c = fpext float %a to double
  %d = fpext float %b to double
  %e = fmul double %c, 3.0
  %f = fmul double %d, 5.0
  %r = fadd double %e, %f
  ret double %r
}

define void @part_and_float.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0, align 1
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load float, ptr %p1, align 1
  %d1 = fpext float %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  %p2 = getelementptr i8, ptr %d, i64 8
  %n2 = load double, ptr %p2, align 1
  call i32 (ptr, ...) @printf(ptr @number, double %n2)
  ret void
}

define void @part_and_float.test() {
  call void (...) @__enzyme_autodiff(ptr @part_and_float, metadata !"enzyme_dup", ptr @part_and_float.x, ptr @part_and_float.a)
  call void (...) @__enzyme_autodiff(ptr @part_and_float, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @part_and_float.x, ptr @part_and_float.b, ptr @part_and_float.c)
  call i32 (ptr, ...) @printf(ptr @part_and_float.name)
  call void @part_and_float.show(ptr @part_and_float.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @part_and_float.show(ptr @part_and_float.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @part_and_float.show(ptr @part_and_float.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@part_and_double.name = private constant [17 x i8] c"part_and_double:\00"
@part_and_double.x = global { double, double } { double 2.0, double 1.0 }, align 16
@part_and_double.a = global { double, double } zeroinitializer, align 16
@part_and_double.b = global { double, double } zeroinitializer, align 16
@part_and_double.c = global { double, double } zeroinitializer, align 16

define double @part_and_double(ptr noalias %x) {
  %m = alloca [16 x i8], align 16
  %n = alloca [16 x i8], align 16
  %v = load <4 x i32>, ptr %x, align 16, !enzyme_type !3
  %s = shufflevector <4 x i32> %v, <4 x i32> poison, <4 x i32> <i32 2, i32 0, i32 1, i32 3>
  store <4 x i32> %s, ptr %m, align 16
  store <4 x i32> %s, ptr %n, align 16
  %p = getelementptr i8, ptr %m, i64 4
  %q = getelementptr i8, ptr %n, i64 4
  %a = load double, ptr %p, align 1
  %b = load double, ptr %q, align 1
  %c = fmul double %a, 3.0
  %d = fmul double %b, 5.0
  %r = fadd double %c, %d
  ret double %r
}

define void @part_and_double.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load double, ptr %p0, align 1
  call i32 (ptr, ...) @printf(ptr @number, double %n0)
  %p1 = getelementptr i8, ptr %d, i64 8
  %n1 = load double, ptr %p1, align 1
  call i32 (ptr, ...) @printf(ptr @number, double %n1)
  ret void
}

define void @part_and_double.test() {
  call void (...) @__enzyme_autodiff(ptr @part_and_double, metadata !"enzyme_dup", ptr @part_and_double.x, ptr @part_and_double.a)
  call void (...) @__enzyme_autodiff(ptr @part_and_double, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @part_and_double.x, ptr @part_and_double.b, ptr @part_and_double.c)
  call i32 (ptr, ...) @printf(ptr @part_and_double.name)
  call void @part_and_double.show(ptr @part_and_double.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @part_and_double.show(ptr @part_and_double.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @part_and_double.show(ptr @part_and_double.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@packed_in_integer.name = private constant [19 x i8] c"packed_in_integer:\00"
@packed_in_integer.x = global <{ i32, double }> <{ i32 1, double 2.0 }>, align 16
@packed_in_integer.a = global <{ i32, double }> <{ i32 0, double 1.0 }>, align 16
@packed_in_integer.b = global <{ i32, double }> <{ i32 0, double 1.0 }>, align 16
@packed_in_integer.c = global <{ i32, double }> <{ i32 0, double 1.0 }>, align 16

define double @packed_in_integer(ptr noalias %x) {
  %m = alloca [16 x i8], align 16
  %n = alloca [16 x i8], align 16
  %v = load i96, ptr %x, align 1
  store i96 %v, ptr %m, align 16
  store i96 %v, ptr %n, align 16
  %p = getelementptr i8, ptr %m, i64 4
  %q = getelementptr i8, ptr %n, i64 4
  %a = load double, ptr %p, align 1
  %b = load double, ptr %q, align 1
  %c = fmul double %a, 3.0
  %d = fmul double %b, 5.0
  %r = fadd double %c, %d
  ret double %r
}

define void @packed_in_integer.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 4
  %n0 = load double, ptr %p0, align 1
  call i32 (ptr, ...) @printf(ptr @number, double %n0)
  ret void
}

define void @packed_in_integer.test() {
  call void (...) @__enzyme_autodiff(ptr @packed_in_integer, metadata !"enzyme_dup", ptr @packed_in_integer.x, ptr @packed_in_integer.a)
  call void (...) @__enzyme_autodiff(ptr @packed_in_integer, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @packed_in_integer.x, ptr @packed_in_integer.b, ptr @packed_in_integer.c)
  call i32 (ptr, ...) @printf(ptr @packed_in_integer.name)
  call void @packed_in_integer.show(ptr @packed_in_integer.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @packed_in_integer.show(ptr @packed_in_integer.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @packed_in_integer.show(ptr @packed_in_integer.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@packed_struct.name = private constant [15 x i8] c"packed_struct:\00"
@packed_struct.x = global <{ i16, float, half }> <{ i16 1, float 2.0, half 2.0 }>, align 16
@packed_struct.a = global <{ i16, float, half }> <{ i16 0, float 1.0, half 1.0 }>, align 16
@packed_struct.b = global <{ i16, float, half }> <{ i16 0, float 1.0, half 1.0 }>, align 16
@packed_struct.c = global <{ i16, float, half }> <{ i16 0, float 1.0, half 1.0 }>, align 16

define double @packed_struct(ptr noalias %x) {
  %v = load <{ i16, float, half }>, ptr %x, align 1
  %a = extractvalue <{ i16, float, half }> %v, 1
  %b = extractvalue <{ i16, float, half }> %v, 2
  %c = fpext float %a to double
  %d = fpext half %b to double
  %e = fmul double %c, 3.0
  %f = fmul double %d, 5.0
  %r = fadd double %e, %f
  ret double %r
}

define void @packed_struct.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 2
  %n0 = load float, ptr %p0, align 1
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 6
  %n1 = load half, ptr %p1, align 1
  %d1 = fpext half %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  ret void
}

define void @packed_struct.test() {
  call void (...) @__enzyme_autodiff(ptr @packed_struct, metadata !"enzyme_dup", ptr @packed_struct.x, ptr @packed_struct.a)
  call void (...) @__enzyme_autodiff(ptr @packed_struct, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @packed_struct.x, ptr @packed_struct.b, ptr @packed_struct.c)
  call i32 (ptr, ...) @printf(ptr @packed_struct.name)
  call void @packed_struct.show(ptr @packed_struct.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @packed_struct.show(ptr @packed_struct.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @packed_struct.show(ptr @packed_struct.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

@halves_of_a_double.name = private constant [20 x i8] c"halves_of_a_double:\00"
@halves_of_a_double.x = global { float, half, half, double } { float 2.0, half 2.0, half 2.0, double 2.0 }, align 16
@halves_of_a_double.a = global { float, half, half, double } { float 0.0, half 0.0, half 0.0, double -1.0 }, align 16
@halves_of_a_double.b = global { float, half, half, double } { float 0.0, half 0.0, half 0.0, double -1.0 }, align 16
@halves_of_a_double.c = global { float, half, half, double } { float 0.0, half 0.0, half 0.0, double -1.0 }, align 16

define double @halves_of_a_double(ptr noalias %x) {
  %v = load <8 x i16>, ptr %x, align 16, !enzyme_type !4
  %s = shufflevector <8 x i16> %v, <8 x i16> poison, <8 x i32> <i32 4, i32 5, i32 0, i32 1, i32 2, i32 3, i32 6, i32 7>
  %i = shufflevector <8 x i16> %s, <8 x i16> poison, <2 x i32> <i32 2, i32 3>
  %j = shufflevector <8 x i16> %s, <8 x i16> poison, <2 x i32> <i32 2, i32 3>
  %k = extractelement <8 x i16> %s, i64 4
  %l = shufflevector <8 x i16> %s, <8 x i16> poison, <4 x i32> <i32 0, i32 1, i32 6, i32 7>
  %a = bitcast <2 x i16> %i to float
  %b = bitcast <2 x i16> %j to float
  %c = bitcast i16 %k to half
  %d = bitcast <4 x i16> %l to double
  %ad = fpext float %a to double
  %bd = fpext float %b to double
  %cd = fpext half %c to double
  %ap = fmul double %ad, 3.0
  %bp = fmul double %bd, 5.0
  %cp = fmul double %cd, 7.0
  %dp = fmul double %d, 0x3FF0000080000000
  %e = fadd double %ap, %bp
  %f = fadd double %e, %cp
  %r = fadd double %f, %dp
  ret double %r
}

define void @halves_of_a_double.show(ptr %d) {
  %p0 = getelementptr i8, ptr %d, i64 0
  %n0 = load float, ptr %p0, align 1
  %d0 = fpext float %n0 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d0)
  %p1 = getelementptr i8, ptr %d, i64 4
  %n1 = load half, ptr %p1, align 1
  %d1 = fpext half %n1 to double
  call i32 (ptr, ...) @printf(ptr @number, double %d1)
  %p2 = getelementptr i8, ptr %d, i64 8
  %n2 = load double, ptr %p2, align 1
  call i32 (ptr, ...) @printf(ptr @number, double %n2)
  ret void
}

define void @halves_of_a_double.test() {
  call void (...) @__enzyme_autodiff(ptr @halves_of_a_double, metadata !"enzyme_dup", ptr @halves_of_a_double.x, ptr @halves_of_a_double.a)
  call void (...) @__enzyme_autodiff(ptr @halves_of_a_double, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr @halves_of_a_double.x, ptr @halves_of_a_double.b, ptr @halves_of_a_double.c)
  call i32 (ptr, ...) @printf(ptr @halves_of_a_double.name)
  call void @halves_of_a_double.show(ptr @halves_of_a_double.a)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @halves_of_a_double.show(ptr @halves_of_a_double.b)
  call i32 (ptr, ...) @printf(ptr @bar)
  call void @halves_of_a_double.show(ptr @halves_of_a_double.c)
  call i32 (ptr, ...) @printf(ptr @line)
  ret void
}

define i32 @main() {
  call void @floats_in_doubles.test()
  call void @array_in_struct.test()
  call void @second_vector.test()
  call void @unknown_number.test()
  call void @halves_and_float.test()
  call void @floats_in_a_double.test()
  call void @moved_double.test()
  call void @part_and_float.test()
  call void @part_and_double.test()
  call void @packed_in_integer.test()
  call void @packed_struct.test()
  call void @halves_of_a_double.test()
  ret i32 0
}

!0 = !{!"Unknown", i32 0, !1, i32 4, !1, i32 8, !2}
!1 = !{!"Float@float"}
!2 = !{!"Float@double"}
!3 = !{!"Unknown", i32 0, !2, i32 8, !2}
!4 = !{!"Unknown", i32 0, !1, i32 4, !5, i32 6, !5, i32 8, !2}
!5 = !{!"Float@half"}
