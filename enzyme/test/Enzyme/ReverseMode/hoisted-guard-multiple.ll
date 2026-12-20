; RUN: %opt %defaultLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t
; RUN: %lli %t

; Both arms of the outer branch can read %z, but each has its own guard.
; The common dominator of the two uses executes even when neither does.
declare double @__enzyme_autodiff(i8*, ...)
declare double @llvm.exp.f64(double)
declare double @llvm.sin.f64(double)
declare void @llvm.trap()

define double @choice(double %x, double %b, i1 %cond, i1 %left, i1 %right) {
entry:
  %z = fmul double %x, %b
  br label %branch
branch:
  br i1 %cond, label %first, label %second
first:
  br i1 %left, label %one, label %skip
second:
  br i1 %right, label %two, label %skip
one:
  %f = call double @llvm.exp.f64(double %z)
  ret double %f
two:
  %g = call double @llvm.sin.f64(double %z)
  ret double %g
skip:
  ret double %x
}

; Here a path avoiding both uses can only trap. An ordinary zero
; derivative on a returning path must still multiply by the infinite %b.
define double @required(double %x, double %b, i1 %cond, i1 %valid) {
entry:
  %z = fmul double %x, %b
  br i1 %cond, label %first, label %two
first:
  br i1 %valid, label %one, label %fail
one:
  %zero = fmul double %z, 0.0
  ret double %zero
two:
  ret double %z
fail:
  call void @llvm.trap()
  unreachable
}

; The shape of a truncated likelihood summed over observations: LLVM hoists
; the product out of the loop, and each arm of the body guards its own use
; of it. With an infinite bound no iteration takes either arm. The arms
; merge at the latch, which postdominates both uses.
define double @loop(double %x, double %b, i1 %finite, i1 %left, i64 %n) {
entry:
  %z = fmul double %x, %b
  br label %body
body:
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %acc = phi double [ 0.0, %entry ], [ %sum, %latch ]
  br i1 %left, label %first, label %second
first:
  br i1 %finite, label %one, label %latch
second:
  br i1 %finite, label %two, label %latch
one:
  %e = call double @llvm.exp.f64(double %z)
  br label %latch
two:
  %s = call double @llvm.sin.f64(double %z)
  br label %latch
latch:
  %t = phi double [ 0.0, %first ], [ 0.0, %second ], [ %e, %one ], [ %s, %two ]
  %sum = fadd double %acc, %t
  %next = add nuw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %body
exit:
  %r = fadd double %sum, %x
  ret double %r
}

; The arms rejoin before the return and each reads %z, so every path uses
; it. Reaching the join must not count as bypassing the uses: an ordinary
; zero derivative still multiplies by the infinite %b.
define double @both(double %x, double %b, i1 %cond) {
entry:
  %z = fmul double %x, %b
  br i1 %cond, label %one, label %two
one:
  %zero = fmul double %z, 0.0
  br label %join
two:
  %e = call double @llvm.exp.f64(double %z)
  br label %join
join:
  %r = phi double [ %zero, %one ], [ %e, %two ]
  ret double %r
}

define i32 @main() {
  %skip = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1, i1, i1)* @choice to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 false, i1 false, i1 false)
  %take = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1, i1, i1)* @choice to i8*), double 0.0, metadata !"enzyme_const", double 2.0, i1 true, i1 true, i1 false)
  %used = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1, i1)* @required to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 true, i1 true)
  %loopskip = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1, i1, i64)* @loop to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 false, i1 false, i64 3)
  %looptake = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1, i1, i64)* @loop to i8*), double 0.0, metadata !"enzyme_const", double 2.0, i1 true, i1 true, i64 3)
  %joined = call double (i8*, ...) @__enzyme_autodiff(i8* bitcast (double (double, double, i1)* @both to i8*), double 1.0, metadata !"enzyme_const", double 0x7FF0000000000000, i1 true)
  %a = fcmp oeq double %skip, 1.0
  %b = fcmp oeq double %take, 2.0
  %c = fcmp uno double %used, %used
  %d = fcmp oeq double %loopskip, 1.0
  %e = fcmp oeq double %looptake, 7.0
  %f = fcmp uno double %joined, %joined
  %ab = and i1 %a, %b
  %abc = and i1 %ab, %c
  %abcd = and i1 %abc, %d
  %abcde = and i1 %abcd, %e
  %ok = and i1 %abcde, %f
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
