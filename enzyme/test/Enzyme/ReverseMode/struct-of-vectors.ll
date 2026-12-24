; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; A vector that holds a number beside zeros keeps its derivative where a struct is
; put together from it: in one function, in the result of a call and in an
; argument. The program returns how many of the gradients are wrong.

declare double @__enzyme_autodiff(i8*, ...)
%two = type { [2 x double] }
declare %two @__enzyme_autodiff2(i8*, ...)

%pair = type { <2 x double>, <2 x double> }
%beside = type { i64, <2 x double> }

; 3x
define double @inside(double %x) {
entry:
  %m = fmul double %x, 3.0
  %v = insertelement <2 x double> zeroinitializer, double %m, i32 0
  %r0 = insertvalue %pair undef, <2 x double> %v, 0
  %r1 = insertvalue %pair %r0, <2 x double> zeroinitializer, 1
  %vec = extractvalue %pair %r1, 0
  %a = extractelement <2 x double> %vec, i32 0
  ret double %a
}

define %pair @make(double %x) noinline {
entry:
  %m = fmul double %x, 3.0
  %n = fmul double %x, 5.0
  %v = insertelement <2 x double> zeroinitializer, double %m, i32 0
  %w = insertelement <2 x double> zeroinitializer, double %n, i32 1
  %r0 = insertvalue %pair undef, <2 x double> %v, 0
  %r1 = insertvalue %pair %r0, <2 x double> %w, 1
  ret %pair %r1
}

; 3x + 5x
define double @called(double %x) {
entry:
  %c = call %pair @make(double %x)
  %v = extractvalue %pair %c, 0
  %w = extractvalue %pair %c, 1
  %a = extractelement <2 x double> %v, i32 0
  %b = extractelement <2 x double> %w, i32 1
  %r = fadd double %a, %b
  ret double %r
}

define %beside @make_beside(double %x, i64 %n) noinline {
entry:
  %m = fmul double %x, 3.0
  %v = insertelement <2 x double> zeroinitializer, double %m, i32 1
  %r0 = insertvalue %beside undef, i64 %n, 0
  %r1 = insertvalue %beside %r0, <2 x double> %v, 1
  ret %beside %r1
}

; 3x * 7
define double @beside_int(double %x) {
entry:
  %c = call %beside @make_beside(double %x, i64 7)
  %n = extractvalue %beside %c, 0
  %v = extractvalue %beside %c, 1
  %a = extractelement <2 x double> %v, i32 1
  %nf = sitofp i64 %n to double
  %r = fmul double %a, %nf
  ret double %r
}

define double @take(%pair %p) noinline {
entry:
  %v = extractvalue %pair %p, 0
  %a = extractelement <2 x double> %v, i32 0
  ret double %a
}

; 3x
define double @passed(double %x) {
entry:
  %m = fmul double %x, 3.0
  %v = insertelement <2 x double> zeroinitializer, double %m, i32 0
  %r0 = insertvalue %pair undef, <2 x double> %v, 0
  %r1 = insertvalue %pair %r0, <2 x double> zeroinitializer, 1
  %r = call double @take(%pair %r1)
  ret double %r
}

define i32 @main() {
entry:
  %d0 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @inside to i8*), double 2.0)
  %w0 = fcmp une double %d0, 3.0
  %d1 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @called to i8*), double 2.0)
  %w1 = fcmp une double %d1, 8.0
  %d2 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @beside_int to i8*), double 2.0)
  %w2 = fcmp une double %d2, 21.0
  %g = call %two (i8*, ...) @__enzyme_autodiff2(i8* bitcast (double (double)* @called to i8*), metadata !"enzyme_width", i64 2, double 2.0)
  %d3 = extractvalue %two %g, 0, 0
  %d4 = extractvalue %two %g, 0, 1
  %w3 = fcmp une double %d3, 8.0
  %w4 = fcmp une double %d4, 8.0
  %d5 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @passed to i8*), double 2.0)
  %w5 = fcmp une double %d5, 3.0
  %i0 = zext i1 %w0 to i32
  %i1 = zext i1 %w1 to i32
  %i2 = zext i1 %w2 to i32
  %i3 = zext i1 %w3 to i32
  %i4 = zext i1 %w4 to i32
  %i5 = zext i1 %w5 to i32
  %s1 = add i32 %i0, %i1
  %s2 = add i32 %s1, %i2
  %s3 = add i32 %s2, %i3
  %s4 = add i32 %s3, %i4
  %s5 = add i32 %s4, %i5
  ret i32 %s5
}
