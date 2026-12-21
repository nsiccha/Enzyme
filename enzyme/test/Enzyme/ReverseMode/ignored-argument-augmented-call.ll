; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s; fi

; The reverse pass of @inner never reads the primal of %lb: @inner only
; subtracts it. So the split derivative of @piece does not tape %lb and passes
; undef for it to @inner's reverse pass. Its augmented forward pass still calls
; the augmented primal of @inner, though, because @inner reads memory, and that
; call takes the primal of %lb. The forward pass therefore has to compute %lb,
; although the call of @inner has no side effect and its result is not used
; there. It once dropped %lb and failed with "Illegal replace ficticious phi"
; for a call computing it, or "calling with wrong number of arguments" in
; recursivelyHandleSubfunction.

target triple = "x86_64-unknown-linux-gnu"

@g = internal global double 0.000000e+00

declare double @__enzyme_autodiff(...)

define internal double @inner(double %x, double %lb) nounwind willreturn readonly noinline {
entry:
  %c = load double, ptr @g
  %y = fmul double %x, %x
  %t = fadd double %y, %c
  %r = fsub double %t, %lb
  ret double %r
}

define internal double @prod(double %a, double %b) nounwind willreturn readnone noinline {
entry:
  %m = fmul double %a, %b
  ret double %m
}

define internal double @piece(double %a, double %b) nounwind willreturn readonly noinline {
entry:
  %lb = call double @prod(double %a, double %b)
  %r = call double @inner(double %a, double %lb)
  ret double %r
}

; The store after the call keeps @piece from being moved into the reverse pass,
; so @piece is differentiated in split mode.
define double @outer(double %a, double %b) {
entry:
  %r = call double @piece(double %a, double %b)
  store double 1.000000e+00, ptr @g
  ret double %r
}

define double @test(double %a, double %b) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @outer, double %a, double %b)
  ret double %r
}

; CHECK: define internal {{.*}} @augmented_piece(double %a, double %b)
; CHECK: %lb = call double @prod(double %a, double %b)
; CHECK: call {{.*}} @augmented_inner(double %a, double %lb)

; CHECK: define internal { double, double } @diffepiece(double %a, double %b, double %differeturn
; CHECK: call { double, double } @diffeinner(double %a, double undef, double %differeturn
