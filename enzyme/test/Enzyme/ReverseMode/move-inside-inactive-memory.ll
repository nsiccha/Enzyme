; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; With runtime activity, memory that is inactive when the program runs is its
; own shadow. The shadow is copied before the program copies its data, so a copy
; to such memory must not write the shadow:
;  - @numbers moves {1 2 3 4} to {1 1 2 4}. Forward mode moved the numbers twice.
;  - @structs moves numbers and integers. Both modes moved the integers twice.
;  - @self copies memory onto itself, as `*p = *p` does. Forward mode zeroed it.
;  - @data moves numbers after constant data was copied over them. Forward mode
;    zeroed them.
; Each line has the derivative in reverse mode, in forward mode, for two
; directions in forward mode, and then the memory after forward mode.

; CHECK: numbers: 8 8 8 8 | 1 1 2 4
; CHECK-NEXT: structs: 22 22 22 22 | 1 1 2 4
; CHECK-NEXT: self: 10 10 10 10 | 1 2 3 4
; CHECK-NEXT: data: 20 20 20 20 | 5 7 4 4

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@table = private constant [2 x double] [double 5.0, double 7.0], align 16
@two = internal global i64 2
@zero = internal global i64 0
@four = private constant [4 x double] [double 1.0, double 2.0, double 3.0, double 4.0]
@pairs = private constant [4 x { double, i64 }] [{ double, i64 } { double 1.0, i64 1 }, { double, i64 } { double 2.0, i64 2 }, { double, i64 } { double 3.0, i64 3 }, { double, i64 } { double 4.0, i64 4 }]
@numbers.text = private constant [36 x i8] c"numbers: %g %g %g %g | %g %g %g %g\0A\00"
@structs.text = private constant [36 x i8] c"structs: %g %g %g %g | %g %g %g %g\0A\00"
@self.text = private constant [33 x i8] c"self: %g %g %g %g | %g %g %g %g\0A\00"
@data.text = private constant [33 x i8] c"data: %g %g %g %g | %g %g %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @llvm.memmove.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @__enzyme_autodiff(...)
declare double @__enzyme_fwddiff(...)
declare [2 x double] @__enzyme_fwddiff_two(...)

@enzyme_runtime_activity = external global i32
@enzyme_width = external global i32
@enzyme_dup = external global i32

define internal double @numbers(ptr noalias %x, ptr noalias %y) noinline {
  %to = getelementptr inbounds double, ptr %y, i64 1
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %to, ptr align 8 %y, i64 16, i1 false)
  %a = load double, ptr %x, align 8
  %p0 = getelementptr inbounds double, ptr %y, i64 0
  %m0 = load double, ptr %p0, align 8
  %p1 = getelementptr inbounds double, ptr %y, i64 1
  %m1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %y, i64 2
  %m2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %y, i64 3
  %m3 = load double, ptr %p3, align 8
  %s1 = fadd double %m0, %m1
  %s2 = fadd double %s1, %m2
  %s3 = fadd double %s2, %m3
  %r = fmul double %s3, %a
  ret double %r
}

define internal double @structs(ptr noalias %x, ptr noalias %y) noinline {
  %to = getelementptr inbounds { double, i64 }, ptr %y, i64 1
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %to, ptr align 8 %y, i64 32, i1 false)
  %a = load double, ptr %x, align 8
  %p0 = getelementptr inbounds { double, i64 }, ptr %y, i64 0
  %v0 = load double, ptr %p0, align 8
  %q0 = getelementptr inbounds { double, i64 }, ptr %y, i64 0, i32 1
  %n0 = load i64, ptr %q0, align 8
  %c0 = sitofp i64 %n0 to double
  %m0 = fmul double %v0, %c0
  %p1 = getelementptr inbounds { double, i64 }, ptr %y, i64 1
  %v1 = load double, ptr %p1, align 8
  %q1 = getelementptr inbounds { double, i64 }, ptr %y, i64 1, i32 1
  %n1 = load i64, ptr %q1, align 8
  %c1 = sitofp i64 %n1 to double
  %m1 = fmul double %v1, %c1
  %p2 = getelementptr inbounds { double, i64 }, ptr %y, i64 2
  %v2 = load double, ptr %p2, align 8
  %q2 = getelementptr inbounds { double, i64 }, ptr %y, i64 2, i32 1
  %n2 = load i64, ptr %q2, align 8
  %c2 = sitofp i64 %n2 to double
  %m2 = fmul double %v2, %c2
  %p3 = getelementptr inbounds { double, i64 }, ptr %y, i64 3
  %v3 = load double, ptr %p3, align 8
  %q3 = getelementptr inbounds { double, i64 }, ptr %y, i64 3, i32 1
  %n3 = load i64, ptr %q3, align 8
  %c3 = sitofp i64 %n3 to double
  %m3 = fmul double %v3, %c3
  %s1 = fadd double %m0, %m1
  %s2 = fadd double %s1, %m2
  %s3 = fadd double %s2, %m3
  %r = fmul double %s3, %a
  ret double %r
}

define internal double @self(ptr noalias %x, ptr noalias %y) noinline {
  %k = load i64, ptr @zero, align 8
  %from = getelementptr inbounds double, ptr %y, i64 %k
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %y, ptr align 8 %from, i64 32, i1 false)
  %a = load double, ptr %x, align 8
  %p0 = getelementptr inbounds double, ptr %y, i64 0
  %m0 = load double, ptr %p0, align 8
  %p1 = getelementptr inbounds double, ptr %y, i64 1
  %m1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %y, i64 2
  %m2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %y, i64 3
  %m3 = load double, ptr %p3, align 8
  %s1 = fadd double %m0, %m1
  %s2 = fadd double %s1, %m2
  %s3 = fadd double %s2, %m3
  %r = fmul double %s3, %a
  ret double %r
}

define internal double @data(ptr noalias %x, ptr noalias %y) noinline {
  %n = load i64, ptr @two, align 8
  %bytes = shl i64 %n, 3
  %to = getelementptr inbounds double, ptr %y, i64 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %to, ptr align 16 @table, i64 %bytes, i1 false)
  call void @llvm.memmove.p0.p0.i64(ptr align 8 %y, ptr align 8 %to, i64 24, i1 false)
  %a = load double, ptr %x, align 8
  %p0 = getelementptr inbounds double, ptr %y, i64 0
  %m0 = load double, ptr %p0, align 8
  %p1 = getelementptr inbounds double, ptr %y, i64 1
  %m1 = load double, ptr %p1, align 8
  %p2 = getelementptr inbounds double, ptr %y, i64 2
  %m2 = load double, ptr %p2, align 8
  %p3 = getelementptr inbounds double, ptr %y, i64 3
  %m3 = load double, ptr %p3, align 8
  %s1 = fadd double %m0, %m1
  %s2 = fadd double %s1, %m2
  %s3 = fadd double %s2, %m3
  %r = fmul double %s3, %a
  ret double %r
}

define i32 @main() {
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %one = alloca double, align 8
  %y = alloca [8 x double], align 16
  store double 3.0, ptr %x, align 8
  store double 1.0, ptr %one, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @numbers, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %dx, ptr @enzyme_dup, ptr %y, ptr %y)
  %numbers.rev = load double, ptr %dx, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %numbers.two = call [2 x double] (...) @__enzyme_fwddiff_two(ptr @numbers, ptr @enzyme_runtime_activity, ptr @enzyme_width, i64 2, ptr @enzyme_dup, ptr %x, ptr %one, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y, ptr %y)
  %numbers.two0 = extractvalue [2 x double] %numbers.two, 0
  %numbers.two1 = extractvalue [2 x double] %numbers.two, 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %numbers.fwd = call double (...) @__enzyme_fwddiff(ptr @numbers, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y)
  %numbers.p0 = getelementptr inbounds double, ptr %y, i64 0
  %numbers.y0 = load double, ptr %numbers.p0, align 8
  %numbers.p1 = getelementptr inbounds double, ptr %y, i64 1
  %numbers.y1 = load double, ptr %numbers.p1, align 8
  %numbers.p2 = getelementptr inbounds double, ptr %y, i64 2
  %numbers.y2 = load double, ptr %numbers.p2, align 8
  %numbers.p3 = getelementptr inbounds double, ptr %y, i64 3
  %numbers.y3 = load double, ptr %numbers.p3, align 8
  call i32 (ptr, ...) @printf(ptr @numbers.text, double %numbers.rev, double %numbers.fwd, double %numbers.two0, double %numbers.two1, double %numbers.y0, double %numbers.y1, double %numbers.y2, double %numbers.y3)
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @pairs, i64 64, i1 false)
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @structs, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %dx, ptr @enzyme_dup, ptr %y, ptr %y)
  %structs.rev = load double, ptr %dx, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @pairs, i64 64, i1 false)
  %structs.two = call [2 x double] (...) @__enzyme_fwddiff_two(ptr @structs, ptr @enzyme_runtime_activity, ptr @enzyme_width, i64 2, ptr @enzyme_dup, ptr %x, ptr %one, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y, ptr %y)
  %structs.two0 = extractvalue [2 x double] %structs.two, 0
  %structs.two1 = extractvalue [2 x double] %structs.two, 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @pairs, i64 64, i1 false)
  %structs.fwd = call double (...) @__enzyme_fwddiff(ptr @structs, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y)
  %structs.p0 = getelementptr inbounds double, ptr %y, i64 0
  %structs.y0 = load double, ptr %structs.p0, align 8
  %structs.p1 = getelementptr inbounds double, ptr %y, i64 2
  %structs.y1 = load double, ptr %structs.p1, align 8
  %structs.p2 = getelementptr inbounds double, ptr %y, i64 4
  %structs.y2 = load double, ptr %structs.p2, align 8
  %structs.p3 = getelementptr inbounds double, ptr %y, i64 6
  %structs.y3 = load double, ptr %structs.p3, align 8
  call i32 (ptr, ...) @printf(ptr @structs.text, double %structs.rev, double %structs.fwd, double %structs.two0, double %structs.two1, double %structs.y0, double %structs.y1, double %structs.y2, double %structs.y3)
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @self, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %dx, ptr @enzyme_dup, ptr %y, ptr %y)
  %self.rev = load double, ptr %dx, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %self.two = call [2 x double] (...) @__enzyme_fwddiff_two(ptr @self, ptr @enzyme_runtime_activity, ptr @enzyme_width, i64 2, ptr @enzyme_dup, ptr %x, ptr %one, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y, ptr %y)
  %self.two0 = extractvalue [2 x double] %self.two, 0
  %self.two1 = extractvalue [2 x double] %self.two, 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %self.fwd = call double (...) @__enzyme_fwddiff(ptr @self, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y)
  %self.p0 = getelementptr inbounds double, ptr %y, i64 0
  %self.y0 = load double, ptr %self.p0, align 8
  %self.p1 = getelementptr inbounds double, ptr %y, i64 1
  %self.y1 = load double, ptr %self.p1, align 8
  %self.p2 = getelementptr inbounds double, ptr %y, i64 2
  %self.y2 = load double, ptr %self.p2, align 8
  %self.p3 = getelementptr inbounds double, ptr %y, i64 3
  %self.y3 = load double, ptr %self.p3, align 8
  call i32 (ptr, ...) @printf(ptr @self.text, double %self.rev, double %self.fwd, double %self.two0, double %self.two1, double %self.y0, double %self.y1, double %self.y2, double %self.y3)
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  store double 0.0, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @data, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %dx, ptr @enzyme_dup, ptr %y, ptr %y)
  %data.rev = load double, ptr %dx, align 8
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %data.two = call [2 x double] (...) @__enzyme_fwddiff_two(ptr @data, ptr @enzyme_runtime_activity, ptr @enzyme_width, i64 2, ptr @enzyme_dup, ptr %x, ptr %one, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y, ptr %y)
  %data.two0 = extractvalue [2 x double] %data.two, 0
  %data.two1 = extractvalue [2 x double] %data.two, 1
  call void @llvm.memcpy.p0.p0.i64(ptr align 16 %y, ptr align 8 @four, i64 32, i1 false)
  %data.fwd = call double (...) @__enzyme_fwddiff(ptr @data, ptr @enzyme_runtime_activity, ptr @enzyme_dup, ptr %x, ptr %one, ptr @enzyme_dup, ptr %y, ptr %y)
  %data.p0 = getelementptr inbounds double, ptr %y, i64 0
  %data.y0 = load double, ptr %data.p0, align 8
  %data.p1 = getelementptr inbounds double, ptr %y, i64 1
  %data.y1 = load double, ptr %data.p1, align 8
  %data.p2 = getelementptr inbounds double, ptr %y, i64 2
  %data.y2 = load double, ptr %data.p2, align 8
  %data.p3 = getelementptr inbounds double, ptr %y, i64 3
  %data.y3 = load double, ptr %data.p3, align 8
  call i32 (ptr, ...) @printf(ptr @data.text, double %data.rev, double %data.fwd, double %data.two0, double %data.two1, double %data.y0, double %data.y1, double %data.y2, double %data.y3)
  ret i32 0
}
