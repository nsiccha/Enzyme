; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; A number keeps its derivative beside the other parts of a struct: behind an
; integer that follows a pointer, and in one vector with an integer. A constant
; vector of long doubles beside a pointer needs no adjoint. The program returns
; how many of the gradients are wrong; each one is 21.

declare double @__enzyme_autodiff(i8*, ...)
declare noalias i8* @malloc(i64)

%behind = type { i8*, i32, float }
%lanes = type { <2 x i32>, i64 }
%long = type { i8*, <2 x x86_fp80>, i64 }

@seven = internal global i32 7
@buffer = internal global [4 x i32] zeroinitializer
@longseven = internal constant x86_fp80 0xK4001E000000000000000

; 3x * 7
define double @behind_int(double %x) {
entry:
  %y = fptrunc double %x to float
  %f3 = fmul float %y, 3.0
  %n = load i32, i32* @seven, align 4
  %n1 = add nsw i32 %n, 0
  %a = call i8* @malloc(i64 8)
  %s0 = insertvalue %behind undef, i8* bitcast ([4 x i32]* @buffer to i8*), 0
  %s1 = insertvalue %behind %s0, i32 %n1, 1
  %s2 = insertvalue %behind %s1, float %f3, 2
  %s = insertvalue %behind %s2, i8* %a, 0
  %q = extractvalue %behind %s, 2
  %qd = fpext float %q to double
  %i = extractvalue %behind %s, 1
  %k = sitofp i32 %i to double
  %r = fmul double %qd, %k
  ret double %r
}

; 3x * 7, the number and the 7 in one vector of integers
define double @one_vector(double %x) {
entry:
  %m = fmul double %x, 3.0
  %mf = fptrunc double %m to float
  %b = bitcast float %mf to i32
  %n = load i32, i32* @seven, align 4
  %n1 = add nsw i32 %n, 0
  %v0 = insertelement <2 x i32> undef, i32 %n1, i32 0
  %v = insertelement <2 x i32> %v0, i32 %b, i32 1
  %s0 = insertvalue %lanes undef, <2 x i32> %v, 0
  %s = insertvalue %lanes %s0, i64 1, 1
  %u = extractvalue %lanes %s, 0
  %qb = extractelement <2 x i32> %u, i32 1
  %qf = bitcast i32 %qb to float
  %q = fpext float %qf to double
  %i = extractelement <2 x i32> %u, i32 0
  %k = sitofp i32 %i to double
  %r = fmul double %q, %k
  ret double %r
}

; 3x * 7, where the 7 is a constant beside a zero
define double @constant_long(double %x) {
entry:
  %a = call i8* @malloc(i64 8)
  %ad = bitcast i8* %a to double*
  %m = fmul double %x, 3.0
  store double %m, double* %ad, align 8
  %v0 = load x86_fp80, x86_fp80* @longseven, align 16
  %v = insertelement <2 x x86_fp80> zeroinitializer, x86_fp80 %v0, i32 1
  %s0 = insertvalue %long undef, i8* %a, 0
  %s1 = insertvalue %long %s0, <2 x x86_fp80> %v, 1
  %s = insertvalue %long %s1, i64 1, 2
  %p = extractvalue %long %s, 0
  %pd = bitcast i8* %p to double*
  %d = load double, double* %pd, align 8
  %u = extractvalue %long %s, 1
  %k0 = extractelement <2 x x86_fp80> %u, i32 1
  %k = fptrunc x86_fp80 %k0 to double
  %r = fmul double %d, %k
  ret double %r
}

define i32 @main() {
entry:
  %d0 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @behind_int to i8*), double 2.0)
  %w0 = fcmp une double %d0, 21.0
  %d1 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @one_vector to i8*), double 2.0)
  %w1 = fcmp une double %d1, 21.0
  %d2 = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double)* @constant_long to i8*), double 2.0)
  %w2 = fcmp une double %d2, 21.0
  %i0 = zext i1 %w0 to i32
  %i1 = zext i1 %w1 to i32
  %i2 = zext i1 %w2 to i32
  %s1 = add i32 %i0, %i1
  %s2 = add i32 %s1, %i2
  ret i32 %s2
}
