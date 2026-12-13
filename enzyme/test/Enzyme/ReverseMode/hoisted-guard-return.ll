; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; Only the second branch can skip a use and still return. A zero adjoint
; times an infinite %a must give NaN, but a skipped infinite %b contributes 0.
declare double @__enzyme_autodiff(i8*, ...)
declare void @llvm.trap()

define double @checked(double %x, double %a, double %b, i1 %valid, i1 %take) {
entry:
  %always = fmul double %x, %a
  %sometimes = fmul double %x, %b
  br i1 %valid, label %checked, label %fail
fail:
  call void @llvm.trap()
  unreachable
checked:
  %result = fmul double %always, 0.0
  br i1 %take, label %use, label %skip
use:
  %sum = fadd double %result, %sometimes
  ret double %sum
skip:
  ret double %result
}

define i32 @main() {
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1)* @checked to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, metadata !"enzyme_const", double 1.0, i1 true, i1 false)
  %skipped = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, double, i1, i1)* @checked to i8*), double 1.0, metadata !"enzyme_const", double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 true, i1 false)
  %a = fcmp uno double %used, %used
  %b = fcmp oeq double %skipped, 0.0
  %ok = and i1 %a, %b
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
