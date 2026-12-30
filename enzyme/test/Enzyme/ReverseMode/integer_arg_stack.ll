; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -; fi

; Before promotion the integer argument can be spilled and read back with
; the same type. The second argument is split into integer vector lanes.
define double @f(i64 %a, i64 %b) noinline {
  %p = alloca i64
  store i64 %a, ptr %p
  %v = load i64, ptr %p
  %d = bitcast i64 %v to double
  %vec = bitcast i64 %b to <2 x i32>
  %i = extractelement <2 x i32> %vec, i64 0
  %f = bitcast i32 %i to float
  %x = fpext float %f to double
  %r = fmul double %d, %x
  ret double %r
}

declare { i64, i64 } @__enzyme_autodiff(...)

define i32 @main() {
  %r = call { i64, i64 } (...) @__enzyme_autodiff(
    ptr @f, metadata !"enzyme_out", i64 4611686018427387904,
    metadata !"enzyme_out", i64 1077936128)
  %da = extractvalue { i64, i64 } %r, 0
  %db = extractvalue { i64, i64 } %r, 1
  %a = icmp eq i64 %da, 4613937818241073152
  %b = icmp eq i64 %db, 1073741824
  %ok = and i1 %a, %b
  %status = select i1 %ok, i32 0, i32 1
  ret i32 %status
}
