; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-lower-globals -passes="enzyme" -S | FileCheck %s --check-prefixes=CHECK,NEEDED; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S | FileCheck %s --check-prefixes=CHECK,IGNORED; fi

; @keep stores its argument, loads it back and squares what it loaded. With
; -enzyme-lower-globals, Enzyme optimizes @keep before it differentiates it and
; forwards the store, so that the reverse pass squares the argument itself: the
; caller has to pass its primal. Without, the reverse pass reads the tape.

target triple = "x86_64-unknown-linux-gnu"

@g = internal global double 0.000000e+00

declare double @__enzyme_autodiff(...)

define internal double @keep(double %s) {
entry:
  store double %s, ptr @g
  %z = load double, ptr @g
  %z2 = fmul double %z, %z
  ret double %z2
}

define internal double @loop(double %x, i64 %n) {
entry:
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %i1, %body ]
  %acc = phi double [ 0.000000e+00, %entry ], [ %acc1, %body ]
  %s = fadd double %x, %acc
  %r = call double @keep(double %s)
  %acc1 = fmul double %r, %r
  %i1 = add i64 %i, 1
  %done = icmp eq i64 %i1, %n
  br i1 %done, label %exit, label %body

exit:
  ret double %acc1
}

define double @outer(double %x, i64 %n) {
entry:
  %r = call double @loop(double %x, i64 %n)
  %q = fmul double %r, %r
  ret double %q
}

define double @test(double %x, i64 %n) {
entry:
  %r = call double (...) @__enzyme_autodiff(ptr @outer, double %x, i64 %n)
  ret double %r
}

; CHECK: define internal { double } @diffeloop(
; NEEDED: call { double } @diffekeep(double %{{.+}}, double %{{.+}})
; IGNORED: call { double } @diffekeep(double undef, double %{{.+}})

; CHECK: define internal { double } @diffekeep(double %s, double %differeturn
; NEEDED: fmul {{.*}}double %{{.+}}, %s
; IGNORED: fmul {{.*}}double %{{.+}}, %z
