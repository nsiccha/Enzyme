; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; A wide switch joins before any product. After the join both arms can
; reach both successors. Only %required is read on every returning path.
; On %zero suppress the unused infinite partial but retain the NaN from
; an unavoidable zero times infinity.
declare double @__enzyme_autodiff(i8*, ...)

define double @regions(double %x, double %a, double %b, i32 %key, i1 %short, i1 %c, i1 %d, i1 %e) {
entry:
  switch i32 %key, label %arm0 [
    i32 1, label %arm1
    i32 2, label %arm2
    i32 3, label %arm3
    i32 4, label %arm4
    i32 5, label %arm5
    i32 6, label %arm6
    i32 7, label %arm7
    i32 8, label %arm8
    i32 9, label %arm9
    i32 10, label %arm10
    i32 11, label %arm11
    i32 12, label %arm12
    i32 13, label %arm13
    i32 14, label %arm14
    i32 15, label %arm15
    i32 16, label %arm16
    i32 17, label %arm17
    i32 18, label %arm18
    i32 19, label %arm19
    i32 20, label %arm20
    i32 21, label %arm21
  ]
arm0: br label %compute
arm1: br label %compute
arm2: br label %compute
arm3: br label %compute
arm4: br label %compute
arm5: br label %compute
arm6: br label %compute
arm7: br label %compute
arm8: br label %compute
arm9: br label %compute
arm10: br label %compute
arm11: br label %compute
arm12: br label %compute
arm13: br label %compute
arm14: br label %compute
arm15: br label %compute
arm16: br label %compute
arm17: br label %compute
arm18: br label %compute
arm19: br label %compute
arm20: br label %compute
arm21: br label %compute
compute:
  %required = fmul double %x, %a
  %optional = fmul double %x, %b
  %v0 = fmul double %x, %b
  %v1 = fmul double %x, %b
  %v2 = fmul double %x, %b
  %v3 = fmul double %x, %b
  %v4 = fmul double %x, %b
  %v5 = fmul double %x, %b
  %v6 = fmul double %x, %b
  %v7 = fmul double %x, %b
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
  %early0 = fadd double %total, %v0
  %early1 = fadd double %early0, %v1
  %early2 = fadd double %early1, %v2
  %early3 = fadd double %early2, %v3
  %early4 = fadd double %early3, %v4
  %early5 = fadd double %early4, %v5
  %early6 = fadd double %early5, %v6
  %early7 = fadd double %early6, %v7
  ret double %early7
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
  %use0 = fadd double %all, %v0
  %use1 = fadd double %use0, %v1
  %use2 = fadd double %use1, %v2
  %use3 = fadd double %use2, %v3
  %use4 = fadd double %use3, %v4
  %use5 = fadd double %use4, %v5
  %use6 = fadd double %use5, %v6
  %use7 = fadd double %use6, %v7
  ret double %use7
}

define i32 @main() {
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1, i1)* @regions to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i32 3, i1 false, i1 false, i1 false, i1 false)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1, i1)* @regions to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i32 17, i1 false, i1 true, i1 true, i1 true)
  %taken = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1, i1)* @regions to i8*), double 1.0, metadata !"enzyme_const", double 2.0, metadata !"enzyme_const", double 3.0, i32 -1, i1 false, i1 true, i1 false, i1 false)
  %a = fcmp oeq double %skipped, 1.0
  %b = fcmp uno double %used, %used
  %c = fcmp oeq double %taken, 56.0
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
