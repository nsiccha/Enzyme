; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli -; fi

; An integer argument can carry the bits of a double, including when a
; different function takes the double out of the low half of the argument.
; All three inputs hold 2.0. Their adjoints must hold 3.0 and zero padding.
define double @inner(i128 %n, double %x) noinline {
  %h = trunc i128 %n to i64
  %d = bitcast i64 %h to double
  %r = fmul double %d, %x
  ret double %r
}

define double @f(i64 %a, i128 %b, i128 %c, double %x) noinline {
  %ad = bitcast i64 %a to double
  %h = trunc i128 %b to i64
  %bd = bitcast i64 %h to double
  %p = fmul double %ad, %x
  %q = fmul double %bd, %x
  %r = call double @inner(i128 %c, double %x)
  %s = fadd double %p, %q
  %t = fadd double %s, %r
  ret double %t
}

declare { i64, i128, i128, double } @__enzyme_autodiff(...)

define i32 @main() {
  %r = call { i64, i128, i128, double } (...) @__enzyme_autodiff(
    ptr @f, metadata !"enzyme_out", i64 4611686018427387904,
    metadata !"enzyme_out", i128 4611686018427387904,
    metadata !"enzyme_out", i128 4611686018427387904, double 3.0)
  %da = extractvalue { i64, i128, i128, double } %r, 0
  %db = extractvalue { i64, i128, i128, double } %r, 1
  %dc = extractvalue { i64, i128, i128, double } %r, 2
  %dx = extractvalue { i64, i128, i128, double } %r, 3
  %a = icmp eq i64 %da, 4613937818241073152
  %b = icmp eq i128 %db, 4613937818241073152
  %c = icmp eq i128 %dc, 4613937818241073152
  %x = fcmp oeq double %dx, 6.0
  %ab = and i1 %a, %b
  %cx = and i1 %c, %x
  %ok = and i1 %ab, %cx
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
