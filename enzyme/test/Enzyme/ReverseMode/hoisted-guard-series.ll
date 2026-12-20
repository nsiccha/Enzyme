; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; Several products share an outer branch and a chain of diamonds. Starting
; at %compute, %required is read on every path (a phi reads its incoming
; edge), while %optional and its operand can be skipped via %right. The
; earlier branch to %outside cannot skip a use of an executed product.
declare double @__enzyme_autodiff(i8*, ...)

define double @series(double %x, double %a, double %b, i1 %run, i1 %short, i1 %c, i1 %d) {
entry:
  br i1 %run, label %compute, label %outside
outside:
  ret double %x
compute:
  %required = fmul double %x, %a
  %base = fmul double %x, %b
  %optional = fadd double %base, %x
  %p = fmul double %x, 2.0
  %q = fmul double %x, 3.0
  %r = fmul double %x, 4.0
  %s = fmul double %x, 5.0
  br i1 %short, label %early, label %chain
early:
  %ab = fadd double %required, %optional
  %pq = fadd double %p, %q
  %rs = fadd double %r, %s
  %all = fadd double %pq, %rs
  %sum = fadd double %ab, %all
  ret double %sum
chain:
  br i1 %c, label %left, label %right
left:
  %taken = fadd double %optional, %p
  br label %join
right:
  br label %join
join:
  %first = phi double [ %taken, %left ], [ %x, %right ]
  br i1 %d, label %one, label %two
one:
  %zero = fmul double %required, 0.0
  br label %end
two:
  %qr = fadd double %q, %r
  %qrs = fadd double %qr, %s
  br label %end
end:
  %last = phi double [ %zero, %one ], [ %required, %two ]
  %extra = phi double [ 0.0, %one ], [ %qrs, %two ]
  %total = fadd double %first, %last
  %result = fadd double %total, %extra
  ret double %result
}

define i32 @main() {
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1)* @series to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 true, i1 false, i1 false, i1 true)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1)* @series to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i1 true, i1 false, i1 false, i1 true)
  %taken = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1, i1, i1)* @series to i8*), double 1.0, metadata !"enzyme_const", double 2.0, metadata !"enzyme_const", double 3.0, i1 true, i1 false, i1 true, i1 false)
  %a = fcmp oeq double %skipped, 1.0
  %b = fcmp uno double %used, %used
  %c = fcmp oeq double %taken, 20.0
  %ab = and i1 %a, %b
  %ok = and i1 %ab, %c
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
