; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -mem2reg -instsimplify -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s

; Under enzyme_const_args_disjoint (see constoriginlaterwrite.ll), a later call
; whose callee declares the arguments it writes through, with the function
; attribute enzymejl_rule_writes, writes only differentiable data when activity
; analysis holds each of them active: @dotdirect then reads the constant %x
; again instead of caching it. A front end sets the attribute on a function
; whose derivative a custom rule replaces, whose code this analysis does not
; read; @fillrule stands for one (it is inactive here only so that the test
; needs no rule). A @noinline step around such a call is covered too.

; sum(x[i] * w): its derivative with respect to w reads every x[i] again.
define double @dotdirect(double* %x, double %w, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s.next, %loop ]
  %xi.ptr = getelementptr inbounds double, double* %x, i64 %i
  %xi = load double, double* %xi.ptr, align 8, !tbaa !6
  %t = fmul double %xi, %w
  %s.next = fadd double %s, %t
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s.next
}

; Stores %v into %out[0]; declares that it writes through its first argument.
define void @fillrule(double* %out, double %v) #0 {
entry:
  store double %v, double* %out, align 8, !tbaa !6
  ret void
}

; The same code without the declaration.
define void @fillundeclared(double* %out, double %v) #1 {
entry:
  store double %v, double* %out, align 8, !tbaa !6
  ret void
}

; A step that only calls @fillrule.
define void @step(double* %out, double %v) {
entry:
  call void @fillrule(double* %out, double %v)
  ret void
}

; A later declared call through the duplicated %out.
define double @declaredcall(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  call void @fillrule(double* %out, double %r)
  ret double %r
}

; The same call inside a step.
define double @declaredstep(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  call void @step(double* %out, double %r)
  ret double %r
}

; The same code without the declaration: the call may write %x.
define double @undeclaredcall(double* %x, double %w, i64 %n, double* %out) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  call void @fillundeclared(double* %out, double %r)
  ret double %r
}

; A declared call through the constant %c, which may share memory with %x.
define double @declaredconstant(double* %x, double %w, i64 %n, double* %out, double* %c) {
entry:
  %r = call double @dotdirect(double* %x, double %w, i64 %n)
  call void @fillrule(double* %c, double %r)
  store double %r, double* %out, align 8, !tbaa !6
  ret double %r
}

define void @test(double %w, i64 %n, double* %out, double* %dout, double* %x, double* %c) {
entry:
  %r0 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @declaredcall, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r1 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @declaredstep, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r2 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*)* @undeclaredcall, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout)
  %r3 = call double (...) @__enzyme_autodiff(double (double*, double, i64, double*, double*)* @declaredconstant, metadata !"enzyme_const", double* %x, double %w, i64 %n, metadata !"enzyme_dup", double* %out, double* %dout, metadata !"enzyme_const", double* %c)
  ret void
}

declare double @__enzyme_autodiff(...)

attributes #0 = { "enzyme_inactive" "enzymejl_rule_writes"="0" }
attributes #1 = { "enzyme_inactive" }

!llvm.module.flags = !{!0}
!0 = !{i32 2, !"enzyme_const_args_disjoint", i32 1}
!4 = !{!"omnipotent char", !5, i64 0}
!5 = !{!"Simple C/C++ TBAA"}
!6 = !{!7, !7, i64 0}
!7 = !{!"double", !4, i64 0}

; CHECK-LABEL: define internal { double } @diffedeclaredcall(
; CHECK:   %r = call fast double @[[A0:augmented_dotdirect[.0-9]*]](double* %x, double %w, i64 %n)
; CHECK: define internal double @[[A0]](
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffedeclaredstep(
; CHECK:   %r = call fast double @[[A1:augmented_dotdirect[.0-9]*]](double* %x, double %w, i64 %n)
; CHECK: define internal double @[[A1]](
; CHECK-NOT: @malloc
; CHECK:   ret double %s.next
; CHECK-LABEL: define internal { double } @diffeundeclaredcall(
; CHECK:   %r_augmented = call { double*, double } @[[A2:augmented_dotdirect[.0-9]*]](double* %x, double %w, i64 %n)
; CHECK: define internal { double*, double } @[[A2]](
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK-LABEL: define internal { double } @diffedeclaredconstant(
; CHECK:   %r_augmented = call { double*, double } @[[A3:augmented_dotdirect[.0-9]*]](double* %x, double %w, i64 %n)
; CHECK: define internal { double*, double } @[[A3]](
; CHECK:   %malloccall = tail call noalias nonnull i8* @malloc(
; CHECK: !{i32 2, !"enzyme_const_origin_relied", i32 1}
