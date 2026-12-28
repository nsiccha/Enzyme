; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,simplifycfg)" -S %s -o %t
; RUN: %FileCheck %s < %t
; RUN: %lli %t
; RUN: %opt -passes="default<O2>" -S %t -o %t.opt
; RUN: %lli %t.opt
;
; The slopes of -log1p(x) at -1 and of -log1p(-x) and -atanh(x) at 1 are -inf.
; Their divisors, 1 + x, 1 - x and 1 - x * x, are +0 there. With nsz on the
; divisor, the code generator negates both sides of the division, which divides
; by a second +0 instead of by -0 and gives +inf.

; CHECK-LABEL: define internal {{.*}} @diffeneg_log1p(
; CHECK: %[[den:.+]] = fadd contract double %x, 1.000000e+00
; CHECK: fdiv contract double %{{.+}}, %[[den]]

; CHECK-LABEL: define internal {{.*}} @diffeneg_atanh(
; CHECK: %[[sq:.+]] = fmul contract double %x, %x
; CHECK: %[[den2:.+]] = fsub contract double 1.000000e+00, %[[sq]]
; CHECK: fdiv contract double %{{.+}}, %[[den2]]

; CHECK-LABEL: define internal {{.*}} @fwddiffeneg_log1p(
; CHECK: %[[den3:.+]] = fadd contract double %x, 1.000000e+00
; CHECK: fdiv contract double %"x'", %[[den3]]

declare double @log1p(double) nounwind readnone
declare double @atanh(double) nounwind readnone
declare double @__enzyme_autodiff(i8*, ...)
declare double @__enzyme_fwddiff(i8*, ...)

define double @neg_log1p(double %x, double %c) {
  %l = call double @log1p(double %x)
  %m = fmul double %l, %c
  %r = fneg double %m
  ret double %r
}

define double @log1p_neg(double %x, double %c) {
  %n = fneg double %x
  %l = call double @log1p(double %n)
  %r = fmul double %l, %c
  ret double %r
}

define double @neg_atanh(double %x, double %c) {
  %l = call double @atanh(double %x)
  %m = fmul double %l, %c
  %r = fneg double %m
  ret double %r
}

define double @d_neg_log1p(double %x, double %c) noinline {
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double)* @neg_log1p to i8*), double %x, metadata !"enzyme_const", double %c)
  ret double %r
}

define double @d_log1p_neg(double %x, double %c) noinline {
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double)* @log1p_neg to i8*), double %x, metadata !"enzyme_const", double %c)
  ret double %r
}

define double @d_neg_atanh(double %x, double %c) noinline {
  %r = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double)* @neg_atanh to i8*), double %x, metadata !"enzyme_const", double %c)
  ret double %r
}

define double @f_neg_log1p(double %x, double %c) noinline {
  %r = call double (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double (double, double)* @neg_log1p to i8*), double %x, double 1.0, metadata !"enzyme_const", double %c)
  ret double %r
}

define i32 @main() {
  %a = call double @d_neg_log1p(double -1.0, double 1.0)
  %b = call double @d_log1p_neg(double 1.0, double 1.0)
  %c = call double @d_neg_atanh(double 1.0, double 1.0)
  %d = call double @f_neg_log1p(double -1.0, double 1.0)
  %e = call double @d_log1p_neg(double 1.0, double -0.5)
  %f = call double @d_neg_log1p(double 1.0, double 3.0)
  %a_ok = fcmp oeq double %a, 0xFFF0000000000000
  %b_ok = fcmp oeq double %b, 0xFFF0000000000000
  %c_ok = fcmp oeq double %c, 0xFFF0000000000000
  %d_ok = fcmp oeq double %d, 0xFFF0000000000000
  %e_ok = fcmp oeq double %e, 0x7FF0000000000000
  %f_ok = fcmp oeq double %f, -1.5
  %ab = and i1 %a_ok, %b_ok
  %cd = and i1 %c_ok, %d_ok
  %ef = and i1 %e_ok, %f_ok
  %abcd = and i1 %ab, %cd
  %ok = and i1 %abcd, %ef
  %ret = select i1 %ok, i32 0, i32 1
  ret i32 %ret
}
