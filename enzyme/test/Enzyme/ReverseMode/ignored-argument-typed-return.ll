; RUN: if [ %llvmver -ge 15 ] && [ %llvmver -lt 17 ]; then %opt < %s %OPnewLoadEnzyme -opaque-pointers=0 -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi

; A pointer returned by a callee is not a floating-point value. Following the
; pointee while tracking %s would walk the recursive type %node indefinitely.
target triple = "x86_64-unknown-linux-gnu"
%node = type { %node*, double }
declare double @__enzyme_autodiff(...)

define internal %node* @put(double* %out, double %s) noinline {
  store double %s, double* %out
  ret %node* null
}

define internal void @keep(double* %out, double %s) noinline {
  %p = call %node* @put(double* %out, double %s)
  ret void
}

define void @run(double* %out, double %x, i64 %n) {
entry:
  br label %body
body:
  %i = phi i64 [ 0, %entry ], [ %next, %body ]
  %s = phi double [ %x, %entry ], [ %sum, %body ]
  %sum = fadd double %s, %x
  %elem = getelementptr double, double* %out, i64 %i
  call void @keep(double* %elem, double %sum)
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %body
exit:
  ret void
}

define void @outer(double* %out, double %x, i64 %n) {
  call void @run(double* %out, double %x, i64 %n)
  %z = load double, double* %out
  %zz = fmul double %z, %z
  store double %zz, double* %out
  ret void
}

define double @test(double* %out, double* %dout, double %x, i64 %n) {
  %r = call double (...) @__enzyme_autodiff(void (double*, double, i64)* @outer, double* %out, double* %dout, double %x, i64 %n)
  ret double %r
}

; CHECK: define internal {{.*}} @differun(
; CHECK: call { double } @diffekeep({{.*}}, double undef)
