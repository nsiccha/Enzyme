; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; Cases 1 and 3 both select %sq. Each execution takes just one edge and
; contributes one copy of %differeturn to the adjoint of %sq.
declare double @__enzyme_autodiff(...)

define double @choose(double %x, i32 %n) {
entry:
  %sq = fmul double %x, %x
  switch i32 %n, label %other [
     i32 1, label %merge
     i32 3, label %merge
     i32 5, label %third
  ]
other:
  %d = fmul double %x, 7.0
  br label %merge
third:
  %t = fmul double %x, 19.0
  br label %merge
merge:
  %v = phi double [ %sq, %entry ], [ %sq, %entry ], [ %d, %other ], [ %t, %third ]
  ret double %v
}

define double @probe(double %x, i32 %n) {
  %dx = call double (...) @__enzyme_autodiff(ptr @choose, double %x, metadata !"enzyme_const", i32 %n)
  ret double %dx
}

; CHECK-LABEL: define internal { double } @diffechoose(
; CHECK-LABEL: invertmerge:
; CHECK-COUNT-3: select {{.*}}double %differeturn, double 0.000000e+00
; CHECK-NOT: fadd
; CHECK-NOT: select
; CHECK: switch
