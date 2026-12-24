; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; A function returns a number beside another value. The derivative of the number
; was lost without a message, as a constant of unknown type, or a pointer that
; nobody uses, made the whole result a pointer.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare noalias ptr @malloc(i64)

define internal { double, double } @square(double %v) {
entry:
  %m = fmul double %v, %v
  %a = insertvalue { double, double } undef, double %m, 0
  %b = insertvalue { double, double } %a, double 0.0, 1
  ret { double, double } %b
}

define internal { double, ptr } @step(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  ret { double, ptr } %b
}

define internal { double, ptr } @again(ptr %x) {
entry:
  %h = call { double, ptr } @step(ptr %x)
  ret { double, ptr } %h
}

define internal double @part({ double, double } %c) {
entry:
  %r = extractvalue { double, double } %c, 0
  ret double %r
}

define double @real(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %c = call { double, double } @square(double %v)
  %r = extractvalue { double, double } %c, 0
  ret double %r
}

define double @number(ptr %x) {
entry:
  %h = call { double, ptr } @step(ptr %x)
  %r = extractvalue { double, ptr } %h, 0
  ret double %r
}

define double @onward(ptr %x) {
entry:
  %h = call { double, ptr } @again(ptr %x)
  %r = extractvalue { double, ptr } %h, 0
  ret double %r
}

; The shadow of the numbers is zero where they are stored beside a pointer.
define double @stored(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = call ptr @malloc(i64 24)
  %c = call { double, double } @square(double %v)
  %a = insertvalue { { double, double }, ptr } undef, { double, double } %c, 0
  %b = insertvalue { { double, double }, ptr } %a, ptr %x, 1
  store { { double, double }, ptr } %b, ptr %m, align 8
  %mp = getelementptr i8, ptr %m, i64 16
  %q = load ptr, ptr %mp, align 8
  %r = load double, ptr %q, align 8
  ret double %r
}

define double @argument(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %c = call { double, double } @square(double %v)
  %r = call double @part({ double, double } %c)
  ret double %r
}

; Only the pointer of the result is used, but @rebuild cannot tell.
define internal { double, ptr } @rebuild(ptr %x) {
entry:
  %h = call { double, ptr } @step(ptr %x)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %a = insertvalue { double, ptr } undef, double %n, 0
  %b = insertvalue { double, ptr } %a, ptr %p, 1
  ret { double, ptr } %b
}

define double @rebuilt(ptr %x) {
entry:
  %h = call { double, ptr } @rebuild(ptr %x)
  %p = extractvalue { double, ptr } %h, 1
  %r = load double, ptr %p, align 8
  ret double %r
}

; Nothing tells the type of the second number.
define internal { double, double } @copied(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %u = load double, ptr %q, align 8
  %a = insertvalue { double, double } undef, double %m, 0
  %b = insertvalue { double, double } %a, double %u, 1
  ret { double, double } %b
}

define double @unknown(ptr %x) {
entry:
  %c = call { double, double } @copied(ptr %x)
  %r = extractvalue { double, double } %c, 0
  ret double %r
}

define internal double @keep({ double, double } %c, ptr %x) {
entry:
  %m = call ptr @malloc(i64 24)
  %a = insertvalue { { double, double }, ptr } undef, { double, double } %c, 0
  %b = insertvalue { { double, double }, ptr } %a, ptr %x, 1
  store { { double, double }, ptr } %b, ptr %m, align 8
  %mp = getelementptr i8, ptr %m, i64 16
  %q = load ptr, ptr %mp, align 8
  %r = load double, ptr %q, align 8
  ret double %r
}

define double @passed(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %c = call { double, double } @square(double %v)
  %r = call double @keep({ double, double } %c, ptr %x)
  ret double %r
}

; The number is not the first part of the pair that is put into the struct.
define double @inner(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, double } { double 0.0, double undef }, double %m, 1
  %b = insertvalue { { double, double }, i64 } undef, { double, double } %a, 0
  %r = extractvalue { { double, double }, i64 } %b, 0, 1
  ret double %r
}

declare double @__enzyme_autodiff(...)

define double @test_real(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @real, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_number(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @number, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_onward(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @onward, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_stored(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @stored, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_argument(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @argument, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_rebuilt(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @rebuilt, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_unknown(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @unknown, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_passed(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @passed, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

define double @test_inner(ptr %x, ptr %dx) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @inner, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

; CHECK: define internal void @differeal(
; CHECK: call { double } @diffesquare(double %v, { double, double } %{{.*}})

; CHECK: define internal void @diffenumber(
; CHECK: call void @diffestep(ptr %x, ptr %"x'", { double, ptr } %{{.*}})

; CHECK: define internal void @diffeonward(
; CHECK: call void @diffeagain(ptr %x, ptr %"x'", { double, ptr } %{{.*}})

; CHECK: define internal void @diffestored(
; CHECK: insertvalue { { double, double }, ptr } {{.*}}, ptr %"x'", 1

; CHECK: define internal void @diffeargument(
; CHECK: call { { double, double } } @diffepart({ double, double } %{{.*}}, double %{{.*}})
; CHECK: call { double } @diffesquare{{[.0-9]*}}(double %v, { double, double } %{{.*}})

; CHECK: define internal void @differebuilt(
; CHECK: call {{.*}} @{{augmented_|diffe}}rebuild(ptr %x, ptr %"x'"

; CHECK: define internal void @diffeunknown(
; CHECK: call void @diffecopied(ptr %x, ptr %"x'", { double, double } %{{.*}})

; CHECK: define internal void @diffepassed(
; CHECK: call { { double, double } } @diffekeep({ double, double } %{{.*}}, ptr %x, ptr %"x'", double %{{.*}})

; CHECK: define internal void @diffeinner(
; CHECK: %[[B:.+]] = load { { double, double }, i64 }, ptr %"b'de"
; CHECK: extractvalue { { double, double }, i64 } %[[B]], 0
