; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; signbit(x) == signbit(y), as clang and Julia fold it: a sign test of
; bits(y) ^ bits(x). Both operands are active floats; the xor and its compare
; only choose a branch, so they have no derivative of their own.
define double @tester(double %x, double %y) {
entry:
  %cstx = bitcast double %x to i64
  %csty = bitcast double %y to i64
  %xor = xor i64 %csty, %cstx
  %same = icmp sgt i64 %xor, -1
  %m = fmul double %x, %y
  %r = select i1 %same, double %m, double %x
  ret double %r
}

define { double, double } @test_derivative(double %x, double %y) {
entry:
  %0 = tail call { double, double } (...) @__enzyme_autodiff(double (double, double)* @tester, double %x, double %y)
  ret { double, double } %0
}

declare { double, double } @__enzyme_autodiff(...)

; CHECK: define internal { double, double } @diffetester(double %x, double %y, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-DAG:   %cstx = bitcast double %x to i64
; CHECK-DAG:   %csty = bitcast double %y to i64
; CHECK:   %xor = xor i64 %csty, %cstx
; CHECK-NEXT:   %same = icmp sgt i64 %xor, -1
; CHECK:   ret { double, double }
; CHECK-NEXT: }
