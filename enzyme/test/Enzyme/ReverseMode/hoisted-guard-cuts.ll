; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; Repeated queries with one read inside a wide switch and one beyond it.
; Skipping early forces required at join, even when its adjoint is zero.
; Optional can be skipped entirely. A non-finite multiplier must give NaN
; in the former case and leave the derivative unchanged in the latter.
declare double @__enzyme_autodiff(i8*, ...)

define double @cuts(double %x, double %a, double %b, i32 %key, i1 %left, i1 %last) {
entry:
  %required = fmul double %x, %a
  %optional = fmul double %x, %b
  %p0 = fmul double %x, 2.0
  %p1 = fmul double %x, 3.0
  %p2 = fmul double %x, 4.0
  %p3 = fmul double %x, 5.0
  %p4 = fmul double %x, 6.0
  %p5 = fmul double %x, 7.0
  %p6 = fmul double %x, 8.0
  %p7 = fmul double %x, 9.0
  %p8 = fmul double %x, 10.0
  %p9 = fmul double %x, 11.0
  switch i32 %key, label %early [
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
arm1: br i1 %left, label %L, label %R
arm2: br i1 %left, label %L, label %R
arm3: br i1 %left, label %L, label %R
arm4: br i1 %left, label %L, label %R
arm5: br i1 %left, label %L, label %R
arm6: br i1 %left, label %L, label %R
arm7: br i1 %left, label %L, label %R
arm8: br i1 %left, label %L, label %R
arm9: br i1 %left, label %L, label %R
arm10: br i1 %left, label %L, label %R
arm11: br i1 %left, label %L, label %R
arm12: br i1 %left, label %L, label %R
arm13: br i1 %left, label %L, label %R
arm14: br i1 %left, label %L, label %R
arm15: br i1 %left, label %L, label %R
arm16: br i1 %left, label %L, label %R
arm17: br i1 %left, label %L, label %R
arm18: br i1 %left, label %L, label %R
arm19: br i1 %left, label %L, label %R
arm20: br i1 %left, label %L, label %R
arm21: br i1 %left, label %L, label %R
early:
  %pair = fadd double %required, %optional
  %early0 = fadd double %pair, %p0
  %early1 = fadd double %early0, %p1
  %early2 = fadd double %early1, %p2
  %early3 = fadd double %early2, %p3
  %early4 = fadd double %early3, %p4
  %early5 = fadd double %early4, %p5
  %early6 = fadd double %early5, %p6
  %early7 = fadd double %early6, %p7
  %early8 = fadd double %early7, %p8
  %early9 = fadd double %early8, %p9
  br i1 %left, label %merge, label %earlyret
earlyret:
  ret double %early9
L:
  br label %merge
merge:
  %v = phi double [ %early9, %early ], [ 0.0, %L ]
  br label %join
R:
  br label %join
join:
  %w = phi double [ %v, %merge ], [ 0.0, %R ]
  %z = fmul double %required, 0.0
  %base = fadd double %x, %w
  %sum = fadd double %base, %z
  br i1 %last, label %taken, label %skip
skip:
  ret double %sum
taken:
  %late = fadd double %sum, %optional
  %late0 = fadd double %late, %p0
  %late1 = fadd double %late0, %p1
  %late2 = fadd double %late1, %p2
  %late3 = fadd double %late2, %p3
  %late4 = fadd double %late3, %p4
  %late5 = fadd double %late4, %p5
  %late6 = fadd double %late5, %p6
  %late7 = fadd double %late6, %p7
  %late8 = fadd double %late7, %p8
  %late9 = fadd double %late8, %p9
  ret double %late9
}

define i32 @main() {
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1)* @cuts to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i32 1, i1 false, i1 false)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1)* @cuts to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i32 7, i1 true, i1 false)
  %taken = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1)* @cuts to i8*), double 1.0, metadata !"enzyme_const", double 2.0, metadata !"enzyme_const", double 3.0, i32 2, i1 false, i1 true)
  %a = fcmp oeq double %skipped, 1.0
  %b = fcmp uno double %used, %used
  %c = fcmp oeq double %taken, 69.0
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
