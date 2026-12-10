; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=power -S -o /dev/null | FileCheck %s --check-prefix=POWER; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=constant_phi -S -o /dev/null | FileCheck %s --check-prefix=CONSTANT; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s --check-prefix=GRAD; fi
;
; Shuffles supply the two lanes' float facts separately. Intersecting those
; explicit offsets with the base's uniform float fact must preserve both lanes.
; The constant phi separately joins <1.0, 0.0>, which has mixed float/Anything
; entries, with a uniform float value, in both incoming orders.
;
; POWER: %acc = phi {{.*}}: {[-1]:Float@double}
; POWER: %selected = select {{.*}}: {[-1]:Float@double}
; POWER: %joined = phi {{.*}}: {[-1]:Float@double}
; CONSTANT: %first = phi {{.*}}: {[-1]:Float@double}
; CONSTANT: %last = phi {{.*}}: {[-1]:Float@double}
;
; For n = 0 the loss is s = 2(a+b); n = 1 gives 1; n >= 2 gives
; s^floor(log2(n)). Exercise the constant, select and loop-carried paths.
; GRAD: n=0 grad=2.000000,2.000000
; GRAD: n=1 grad=0.000000,0.000000
; GRAD: n=2 grad=2.000000,2.000000
; GRAD: n=4 grad=16.000000,16.000000
; GRAD: n=8 grad=96.000000,96.000000

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

define void @power(<2 x double> %z, i64 %n, ptr %out) {
entry:
  %base = fmul <2 x double> %z, <double 2.0, double 2.0>
  br label %loop
loop:
  %count = phi i64 [ %n, %entry ], [ %next, %back ]
  %acc = phi <2 x double> [ <double 1.0, double 0.0>, %entry ], [ %joined, %back ]
  %odd = trunc i64 %count to i1
  %mask0 = insertelement <2 x i1> poison, i1 %odd, i64 0
  %mask = shufflevector <2 x i1> %mask0, <2 x i1> poison, <2 x i32> zeroinitializer
  %selected = select <2 x i1> %mask, <2 x double> %acc, <2 x double> %base
  %more = icmp ugt i64 %count, 1
  br i1 %more, label %multiply, label %join
multiply:
  %lo = shufflevector <2 x double> %acc, <2 x double> poison, <2 x i32> zeroinitializer
  %hi = shufflevector <2 x double> %acc, <2 x double> poison, <2 x i32> <i32 1, i32 1>
  %p = fmul <2 x double> %lo, %base
  %q = fmul <2 x double> %hi, %base
  %product = fadd <2 x double> %p, %q
  br label %join
join:
  %joined = phi <2 x double> [ %selected, %loop ], [ %product, %multiply ]
  %done = icmp ult i64 %count, 2
  br i1 %done, label %exit, label %back
back:
  %next = lshr i64 %count, 1
  br label %loop
exit:
  store <2 x double> %joined, ptr %out
  ret void
}

define void @constant_phi(<2 x double> %z, i1 %cond, ptr %out1, ptr %out2) {
entry:
  %square = fmul <2 x double> %z, %z
  br i1 %cond, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
  %first = phi <2 x double> [ <double 1.0, double 0.0>, %left ], [ %square, %right ]
  %last = phi <2 x double> [ %square, %left ], [ <double 1.0, double 0.0>, %right ]
  store <2 x double> %first, ptr %out1
  store <2 x double> %last, ptr %out2
  ret void
}

define double @loss(double %a, double %b, i64 %n) {
entry:
  %out = alloca <2 x double>
  %v0 = insertelement <2 x double> poison, double %a, i64 0
  %v = insertelement <2 x double> %v0, double %b, i64 1
  call void @power(<2 x double> %v, i64 %n, ptr %out)
  %value = load <2 x double>, ptr %out
  %lo = extractelement <2 x double> %value, i64 0
  %hi = extractelement <2 x double> %value, i64 1
  %sum = fadd double %lo, %hi
  ret double %sum
}

declare { double, double } @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)
@fmt = private constant [18 x i8] c"n=%ld grad=%f,%f\0A\00"

define void @check(i64 %n) {
entry:
  %grad = call { double, double } (ptr, ...) @__enzyme_autodiff(ptr @loss, double 0.5, double 1.5, metadata !"enzyme_const", i64 %n)
  %a = extractvalue { double, double } %grad, 0
  %b = extractvalue { double, double } %grad, 1
  call i32 (ptr, ...) @printf(ptr @fmt, i64 %n, double %a, double %b)
  ret void
}

define i32 @main() {
entry:
  call void @check(i64 0)
  call void @check(i64 1)
  call void @check(i64 2)
  call void @check(i64 4)
  call void @check(i64 8)
  ret i32 0
}
