; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; A wide switch feeds two lanes without first joining. Skipping L0
; forces R3, but either successor of R3 is possible. Thus the product
; read in L0 and R3 must retain 0 * Inf, while the products read in
; L0 and R4 must be protected on the R0 to L4 path.
declare double @__enzyme_autodiff(i8*, ...)

define double @gaps(double %x, double %a, double %b, i32 %key, i1 %left, i1 %stay, i1 %last) {
entry:
  %required = fmul double %x, %a
  %optional = fmul double %x, %b
  %p = fmul double %x, 2.0
  %q = fmul double %x, 3.0
  %r = fmul double %x, 4.0
  %s = fmul double %x, 5.0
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
arm0: br i1 %left, label %L0, label %R0
arm1: br i1 %left, label %L0, label %R0
arm2: br i1 %left, label %L0, label %R0
arm3: br i1 %left, label %L0, label %R0
arm4: br i1 %left, label %L0, label %R0
arm5: br i1 %left, label %L0, label %R0
arm6: br i1 %left, label %L0, label %R0
arm7: br i1 %left, label %L0, label %R0
arm8: br i1 %left, label %L0, label %R0
arm9: br i1 %left, label %L0, label %R0
arm10: br i1 %left, label %L0, label %R0
arm11: br i1 %left, label %L0, label %R0
arm12: br i1 %left, label %L0, label %R0
arm13: br i1 %left, label %L0, label %R0
arm14: br i1 %left, label %L0, label %R0
arm15: br i1 %left, label %L0, label %R0
arm16: br i1 %left, label %L0, label %R0
arm17: br i1 %left, label %L0, label %R0
arm18: br i1 %left, label %L0, label %R0
arm19: br i1 %left, label %L0, label %R0
arm20: br i1 %left, label %L0, label %R0
arm21: br i1 %left, label %L0, label %R0
L0:
  %both = fadd double %required, %optional
  %pq = fadd double %p, %q
  %rs = fadd double %r, %s
  %extra = fadd double %pq, %rs
  %early = fadd double %both, %extra
  br i1 %stay, label %L1, label %R1
R0:
  br label %R1
L1:
  br i1 %stay, label %L2, label %R2
R1:
  %v1 = phi double [ %early, %L0 ], [ 0.0, %R0 ]
  br label %R2
L2:
  br i1 %stay, label %L3, label %R3
R2:
  %v2 = phi double [ %early, %L1 ], [ %v1, %R1 ]
  br label %R3
L3:
  br i1 %last, label %R4, label %L4
R3:
  %v3 = phi double [ %early, %L2 ], [ %v2, %R2 ]
  %z = fmul double %required, 0.0
  %sum = fadd double %v3, %z
  br i1 %last, label %R4, label %L4
L4:
  %l = phi double [ %early, %L3 ], [ %sum, %R3 ]
  %skip = fadd double %x, %l
  ret double %skip
R4:
  %v4 = phi double [ %early, %L3 ], [ %sum, %R3 ]
  %late = fadd double %optional, %v4
  %a1 = fadd double %late, %p
  %a2 = fadd double %a1, %q
  %a3 = fadd double %a2, %r
  %a4 = fadd double %a3, %s
  %taken = fadd double %x, %a4
  ret double %taken
}

define i32 @main() {
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1)* @gaps to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i32 1, i1 false, i1 false, i1 false)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1)* @gaps to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i32 7, i1 false, i1 true, i1 false)
  %taken = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i32, i1, i1, i1)* @gaps to i8*), double 1.0, metadata !"enzyme_const", double 2.0, metadata !"enzyme_const", double 3.0, i32 -1, i1 false, i1 false, i1 true)
  %a = fcmp oeq double %skipped, 1.0
  %b = fcmp uno double %used, %used
  %c = fcmp oeq double %taken, 18.0
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
