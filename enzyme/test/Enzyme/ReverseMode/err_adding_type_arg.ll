; RUN: if [ %llvmver -lt 16 ]; then not %opt < %s %OPloadEnzyme -enzyme-preopt=false -enzyme -S 2>&1 | FileCheck %s; fi
; RUN: not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S 2>&1 | FileCheck %s

; An active integer argument is passed on to a call. The derivative coming back
; from the call has to be added to that of the argument, but there is no
; floating point type to add it as. The argument is not an instruction, which
; used to make this an llvm_unreachable rather than an error. Half of this one
; is a number, whose derivative must not get lost. For one that is only an
; integer, see integer_arg_zero.ll.

define double @inner(i128 %n, double %x) noinline {
entry:
  %h = trunc i128 %n to i64
  %s = bitcast i64 %h to double
  %r = fmul double %s, %x
  ret double %r
}

define double @mid(i128 %n, double %x) noinline {
entry:
  %r = call double @inner(i128 %n, double %x)
  ret double %r
}

define { i128, double } @caller(i128 %n, double %x) {
entry:
  %r = call { i128, double } (...) @__enzyme_autodiff(ptr @mid, metadata !"enzyme_out", i128 %n, double %x)
  ret { i128, double } %r
}

declare { i128, double } @__enzyme_autodiff(...)

; CHECK: error: {{.*}}in function preprocess_mid double (i128, double): Enzyme: Cannot deduce adding type of: i128 %n
; CHECK: fn: {{.*}}
; CHECK: define double @preprocess_mid(i128 %n, double %x)
; CHECK: <analysis>
; CHECK: i128 %n: {[-1]:Integer}, intvals: {}
; CHECK: </analysis>
; CHECK-NOT: UNREACHABLE
