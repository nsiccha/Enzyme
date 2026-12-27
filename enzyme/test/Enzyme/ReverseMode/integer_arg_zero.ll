; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi

; An integer has no derivative. Where one is asked for, it is zero, also if the
; integer is passed on to a call. A function that is called through a pointer
; has a place for it in what it returns.

define double @inner(i64 %n, double %x) noinline {
entry:
  %c = icmp ult i64 %n, 4
  %s = select i1 %c, double %x, double 0.000000e+00
  %r = fmul double %s, %x
  ret double %r
}

define double @mid(i64 %n, double %x) noinline {
entry:
  %r = call double @inner(i64 %n, double %x)
  ret double %r
}

define { i64, double } @caller(i64 %n, double %x) {
entry:
  %r = call { i64, double } (...) @__enzyme_autodiff(ptr @mid, metadata !"enzyme_out", i64 %n, double %x)
  ret { i64, double } %r
}

declare { i64, double } @__enzyme_autodiff(...)

; CHECK: define internal { i64, double } @diffemid(i64 %n, double %x, double %differeturn)
; CHECK: store i64 0, ptr %"n'de"
; CHECK: %[[back:.+]] = call { i64, double } @diffeinner(i64 %n, double %x, double %{{.+}})
; CHECK-NOT: store i64
; CHECK: %[[dx:.+]] = extractvalue { i64, double } %[[back]], 1
; CHECK: fadd {{.*}}double %{{.+}}, %[[dx]]
; CHECK-NOT: store i64
; CHECK: %[[dn:.+]] = load i64, ptr %"n'de"
; CHECK: insertvalue { i64, double } undef, i64 %[[dn]], 0
; CHECK: ret { i64, double }
