; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; The reverse of a function that is called through a pointer takes the adjoint
; of the numbers it returns, so a call that does not use them passes zero. A
; pair is no pointer, also if one of its numbers is of unknown type. The reverse
; takes no adjoint of a result that holds an integer or a pointer as well, and
; none of a pointer.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

define double @ignored(ptr %step, ptr %x, ptr %out) {
entry:
  %v = load double, ptr %x, align 8
  %h = call double %step(ptr %out, double %v)
  %r = load double, ptr %out, align 8
  ret double %r
}

define double @compared(ptr %step, ptr %x, ptr %out) {
entry:
  %v = load double, ptr %x, align 8
  %h = call double %step(ptr %out, double %v)
  %c = fcmp ogt double %h, 1.000000e+00
  %r = select i1 %c, double 2.000000e+00, double 3.000000e+00
  ret double %r
}

define double @pair(ptr %step, ptr %x, ptr %out) {
entry:
  %v = load double, ptr %x, align 8
  %h = call { double, double } %step(ptr %out, double %v)
  %r = extractvalue { double, double } %h, 0
  ret double %r
}

define double @array(ptr %step, ptr %x, ptr %out) {
entry:
  %v = load double, ptr %x, align 8
  %h = call [2 x double] %step(ptr %out, double %v)
  %r = extractvalue [2 x double] %h, 0
  ret double %r
}

define double @status(ptr %step, ptr %x, ptr %out) {
entry:
  %v = load double, ptr %x, align 8
  %h = call { double, i64 } %step(ptr %out, double %v)
  %n = extractvalue { double, i64 } %h, 1
  %c = icmp eq i64 %n, 0
  %o = load double, ptr %out, align 8
  %r = select i1 %c, double %o, double 0.000000e+00
  ret double %r
}

define double @pointer(ptr %step, ptr %x, ptr %out) {
entry:
  %h = call ptr %step(ptr %x)
  %v = load double, ptr %h, align 8
  %r = fmul double %v, %v
  ret double %r
}

define double @nested(ptr %step, ptr %x, ptr %out) {
entry:
  %h = call { double, ptr } %step(ptr %x)
  %w = insertvalue { i64, { double, ptr } } undef, { double, ptr } %h, 1
  %g = extractvalue { i64, { double, ptr } } %w, 1
  %p = extractvalue { double, ptr } %g, 1
  %v = load double, ptr %p, align 8
  %r = fmul double %v, %v
  ret double %r
}

; The number that is used is not the one of the call.
define double @overwritten(ptr %step, ptr %x, ptr %out) {
entry:
  %h = call { double, ptr } %step(ptr %x)
  %p = extractvalue { double, ptr } %h, 1
  %o = load double, ptr %x, align 8
  %w = insertvalue { double, ptr } %h, double %o, 0
  %n = extractvalue { double, ptr } %w, 0
  %v = load double, ptr %p, align 8
  %r = fadd double %v, %n
  ret double %r
}

declare double @__enzyme_autodiff(...)

define void @test(ptr %step, ptr %dstep, ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %a = call double (...) @__enzyme_autodiff(ptr @ignored, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %b = call double (...) @__enzyme_autodiff(ptr @compared, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %c = call double (...) @__enzyme_autodiff(ptr @pair, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %d = call double (...) @__enzyme_autodiff(ptr @array, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %e = call double (...) @__enzyme_autodiff(ptr @status, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %f = call double (...) @__enzyme_autodiff(ptr @pointer, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %g = call double (...) @__enzyme_autodiff(ptr @nested, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  %h = call double (...) @__enzyme_autodiff(ptr @overwritten, metadata !"enzyme_dup", ptr %step, ptr %dstep, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %out, ptr %dout)
  ret void
}

; CHECK: define internal void @diffeignored(
; CHECK: call { double } %{{.*}}(ptr %out, ptr %"out'", double %v, double 0.000000e+00, ptr %{{.*}})
; CHECK: define internal void @diffecompared(
; CHECK: call { double } %{{.*}}(ptr %out, ptr %"out'", double %v, double 0.000000e+00, ptr %{{.*}})
; CHECK: define internal void @diffepair(
; CHECK: %[[pair:.+]] = load { double, double }, ptr %"h'de"
; CHECK: call { double } %{{.*}}(ptr %out, ptr %"out'", double %v, { double, double } %[[pair]], ptr %{{.*}})
; CHECK: define internal void @diffearray(
; CHECK: %[[array:.+]] = load [2 x double], ptr %"h'de"
; CHECK: call { double } %{{.*}}(ptr %out, ptr %"out'", double %v, [2 x double] %[[array]], ptr %{{.*}})
; CHECK: define internal void @diffestatus(
; CHECK: call { double } %{{.*}}(ptr %out, ptr %"out'", double %v, ptr %{{.*}})
; CHECK: define internal void @diffepointer(
; CHECK: call {} %{{.*}}(ptr %x, ptr %"x'", ptr %{{.*}})
; CHECK: define internal void @diffenested(
; CHECK: call {} %{{.*}}(ptr %x, ptr %"x'", ptr %{{.*}})
; CHECK: define internal void @diffeoverwritten(
; CHECK: call {} %{{.*}}(ptr %x, ptr %"x'", ptr %{{.*}})
