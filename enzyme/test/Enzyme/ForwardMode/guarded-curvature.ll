; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; At x = 0 the two contributions to the adjoint of exp(x) cancel.
; Differentiating that zero adjoint must still give -1. If exp underflows,
; the discarded log must contribute neither a gradient nor curvature.
declare double @__enzyme_autodiff(i8*, ...)
declare double @__enzyme_fwddiff(i8*, ...)
declare double @llvm.exp.f64(double)
declare double @llvm.log.f64(double)

define double @guarded(double %x) {
  %r = call double @llvm.exp.f64(double %x)
  %ok = fcmp ogt double %r, 0.0
  %l = call double @llvm.log.f64(double %r)
  %v = fsub double %l, %r
  %y = select i1 %ok, double %v, double 0xFFF0000000000000
  ret double %y
}

define double @score(double %x) {
  %g = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @guarded to i8*), double %x)
  ret double %g
}

define double @curvature(double %x) {
  %h = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double)* @score to i8*), double %x, double 1.0)
  ret double %h
}

define i32 @main() {
  %g = call double @score(double 0.0)
  %h = call double @curvature(double 0.0)
  %s = call double @score(double -1.000000e+03)
  %t = call double @curvature(double -1.000000e+03)
  %a = fcmp oeq double %g, 0.0
  %b = fcmp oeq double %h, -1.0
  %c = fcmp oeq double %s, 0.0
  %d = fcmp oeq double %t, 0.0
  %taken = and i1 %a, %b
  %skipped = and i1 %c, %d
  %ok = and i1 %taken, %skipped
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
