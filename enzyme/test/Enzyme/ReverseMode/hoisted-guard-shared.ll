; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; Both branches can reach both successors. Only %required is read on
; every returning path from %compute. On %zero an infinite partial of
; %optional must be suppressed, but 0 * Inf for %required must stay NaN.
declare double @__enzyme_autodiff(i8*, ...)

define double @shared(double %x, double %a, double %b, i1 %run, i1 %short, i1 %c, i1 %d, i1 %e) {
entry:
  br i1 %run, label %compute, label %outside
outside:
  ret double %x
compute:
  %required = fmul double %x, %a
  %optional = fmul double %x, %b
  %p = fmul double %x, 2.0
  %q = fmul double %x, 3.0
  %r = fmul double %x, 4.0
  %s = fmul double %x, 5.0
  %t = fmul double %x, 6.0
  %u = fmul double %x, 7.0
  br i1 %short, label %early, label %branch
early:
  %ab = fadd double %required, %optional
  %pq = fadd double %p, %q
  %rs = fadd double %r, %s
  %tu = fadd double %t, %u
  %first = fadd double %ab, %pq
  %second = fadd double %rs, %tu
  %total = fadd double %first, %second
  ret double %total
branch:
  br i1 %c, label %left, label %right
left:
  br i1 %d, label %zero, label %use
right:
  br i1 %e, label %use, label %zero
zero:
  %z = fmul double %required, 0.0
  %result = fadd double %x, %z
  ret double %result
use:
  %v = fadd double %required, %p
  %w = fadd double %optional, %r
  %vw = fadd double %v, %w
  %qt = fadd double %q, %t
  %su = fadd double %s, %u
  %extra = fadd double %qt, %su
  %all = fadd double %vw, %extra
  ret double %all
}

define i32 @main() {
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1, i1)* @shared to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 true, i1 false, i1 false, i1 false, i1 false)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1, i1)* @shared to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i1 true, i1 false, i1 true, i1 true, i1 true)
  %taken = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1, i1)* @shared to i8*), double 1.0, metadata !"enzyme_const", double 2.0, metadata !"enzyme_const", double 3.0, i1 true, i1 false, i1 true, i1 false, i1 false)
  %a = fcmp oeq double %skipped, 1.0
  %b = fcmp uno double %used, %used
  %c = fcmp oeq double %taken, 32.0
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
