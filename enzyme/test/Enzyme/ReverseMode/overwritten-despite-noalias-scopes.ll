; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s --check-prefix=KEPT; fi

; When a function with noalias arguments is inlined, LLVM marks its accesses with
; scopes. If the call was in a loop, they only say that two accesses of one round
; are separate. A later round may still overwrite what was read, so the reverse
; pass needs a copy of it.
;  - @stepped is an inlined time step from one half of a buffer to the other one.
;  - @called is the same step, which reads and writes in two functions.
;  - @outside has its loop inside of the inlined function. The scopes hold for all
;    rounds there, and nothing else says that the two halves are separate. The
;    reverse pass has to load the value again and must not keep a copy.
; Each derivative is printed for one direction and then for two.

; CHECK: stepped: 448 1024 | 448 1024 | 448 1024
; CHECK-NEXT: called: 448 1024 | 448 1024 | 448 1024
; CHECK-NEXT: outside: 10 4 | 10 4 | 10 4

; KEPT-LABEL: define internal void @diffeoutside(
; KEPT-NOT: malloc
; KEPT: ret void

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@rounds = internal global i64 3
@count = internal global i64 2
@offset = internal global i64 2
@stepped.text = private constant [32 x i8] c"stepped: %g %g | %g %g | %g %g\0A\00"
@called.text = private constant [31 x i8] c"called: %g %g | %g %g | %g %g\0A\00"
@outside.text = private constant [32 x i8] c"outside: %g %g | %g %g | %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)
declare void @llvm.experimental.noalias.scope.decl(metadata)

define internal double @get(ptr nocapture readonly %p) noinline nofree nosync nounwind willreturn argmemonly readonly {
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  ret double %vv
}

define internal void @put(ptr nocapture writeonly %q, double %v) noinline nofree nosync nounwind willreturn argmemonly {
  store double %v, ptr %q, align 8
  ret void
}

define internal double @stepped(ptr noalias %x, ptr noalias %u) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %from = and i64 %t, 1
  %p = getelementptr inbounds double, ptr %u, i64 %from
  %t.next = add nuw nsw i64 %t, 1
  %to = and i64 %t.next, 1
  %q = getelementptr inbounds double, ptr %u, i64 %to
  call void @llvm.experimental.noalias.scope.decl(metadata !0)
  call void @llvm.experimental.noalias.scope.decl(metadata !3)
  %v = load double, ptr %p, align 8, !alias.scope !3, !noalias !0
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  store double %w, ptr %q, align 8, !alias.scope !0, !noalias !3
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  %last = and i64 %n, 1
  %end = getelementptr inbounds double, ptr %u, i64 %last
  %r = load double, ptr %end, align 8
  ret double %r
}

define internal double @called(ptr noalias %x, ptr noalias %u) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %from = and i64 %t, 1
  %p = getelementptr inbounds double, ptr %u, i64 %from
  %t.next = add nuw nsw i64 %t, 1
  %to = and i64 %t.next, 1
  %q = getelementptr inbounds double, ptr %u, i64 %to
  call void @llvm.experimental.noalias.scope.decl(metadata !0)
  call void @llvm.experimental.noalias.scope.decl(metadata !3)
  %vv = call double @get(ptr %p), !alias.scope !3, !noalias !0
  %w = fmul double %vv, %s
  call void @put(ptr %q, double %w), !alias.scope !0, !noalias !3
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  %last = and i64 %n, 1
  %end = getelementptr inbounds double, ptr %u, i64 %last
  %r = load double, ptr %end, align 8
  ret double %r
}

define internal double @outside(ptr noalias %x, ptr noalias %u) noinline {
entry:
  %n = load i64, ptr @count, align 8
  %s = load double, ptr %x, align 8
  %o = load i64, ptr @offset, align 8
  %out = getelementptr inbounds double, ptr %u, i64 %o
  call void @llvm.experimental.noalias.scope.decl(metadata !5)
  call void @llvm.experimental.noalias.scope.decl(metadata !8)
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %p = getelementptr inbounds double, ptr %u, i64 %t
  %v = load double, ptr %p, align 8, !alias.scope !8, !noalias !5
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  %r.next = fadd double %r, %w
  %q = getelementptr inbounds double, ptr %out, i64 %t
  store double %s, ptr %q, align 8, !alias.scope !5, !noalias !8
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define i32 @main() {
  %x = alloca double, align 8
  %u = alloca [4 x double], align 16
  %dx0 = alloca double, align 8
  %du0 = alloca [4 x double], align 16
  %dx1 = alloca double, align 8
  %du1 = alloca [4 x double], align 16
  %dx2 = alloca double, align 8
  %du2 = alloca [4 x double], align 16
  %u1 = getelementptr inbounds double, ptr %u, i64 1
  store double 2.0, ptr %x, align 8
  store double 0.0, ptr %dx0, align 8
  store [4 x double] zeroinitializer, ptr %du0, align 16
  store double 0.0, ptr %dx1, align 8
  store [4 x double] zeroinitializer, ptr %du1, align 16
  store double 0.0, ptr %dx2, align 8
  store [4 x double] zeroinitializer, ptr %du2, align 16
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @stepped, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %u, ptr %du0)
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @stepped, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %u, ptr %du1, ptr %du2)
  %stepped.x0 = load double, ptr %dx0, align 8
  %stepped.u0 = load double, ptr %du0, align 16
  %stepped.x1 = load double, ptr %dx1, align 8
  %stepped.u1 = load double, ptr %du1, align 16
  %stepped.x2 = load double, ptr %dx2, align 8
  %stepped.u2 = load double, ptr %du2, align 16
  call i32 (ptr, ...) @printf(ptr @stepped.text, double %stepped.x0, double %stepped.u0, double %stepped.x1, double %stepped.u1, double %stepped.x2, double %stepped.u2)
  store double 0.0, ptr %dx0, align 8
  store [4 x double] zeroinitializer, ptr %du0, align 16
  store double 0.0, ptr %dx1, align 8
  store [4 x double] zeroinitializer, ptr %du1, align 16
  store double 0.0, ptr %dx2, align 8
  store [4 x double] zeroinitializer, ptr %du2, align 16
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @called, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %u, ptr %du0)
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @called, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %u, ptr %du1, ptr %du2)
  %called.x0 = load double, ptr %dx0, align 8
  %called.u0 = load double, ptr %du0, align 16
  %called.x1 = load double, ptr %dx1, align 8
  %called.u1 = load double, ptr %du1, align 16
  %called.x2 = load double, ptr %dx2, align 8
  %called.u2 = load double, ptr %du2, align 16
  call i32 (ptr, ...) @printf(ptr @called.text, double %called.x0, double %called.u0, double %called.x1, double %called.u1, double %called.x2, double %called.u2)
  store double 0.0, ptr %dx0, align 8
  store [4 x double] zeroinitializer, ptr %du0, align 16
  store double 0.0, ptr %dx1, align 8
  store [4 x double] zeroinitializer, ptr %du1, align 16
  store double 0.0, ptr %dx2, align 8
  store [4 x double] zeroinitializer, ptr %du2, align 16
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @outside, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %u, ptr %du0)
  store double 1.0, ptr %u, align 16
  store double 3.0, ptr %u1, align 8
  call void (...) @__enzyme_autodiff(ptr @outside, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %u, ptr %du1, ptr %du2)
  %outside.x0 = load double, ptr %dx0, align 8
  %outside.u0 = load double, ptr %du0, align 16
  %outside.x1 = load double, ptr %dx1, align 8
  %outside.u1 = load double, ptr %du1, align 16
  %outside.x2 = load double, ptr %dx2, align 8
  %outside.u2 = load double, ptr %du2, align 16
  call i32 (ptr, ...) @printf(ptr @outside.text, double %outside.x0, double %outside.u0, double %outside.x1, double %outside.u1, double %outside.x2, double %outside.u2)
  ret i32 0
}

!0 = !{!1}
!1 = distinct !{!1, !2, !"step: q"}
!2 = distinct !{!2, !"step"}
!3 = !{!4}
!4 = distinct !{!4, !2, !"step: p"}
!5 = !{!6}
!6 = distinct !{!6, !7, !"sum: q"}
!7 = distinct !{!7, !"sum"}
!8 = !{!9}
!9 = distinct !{!9, !7, !"sum: p"}
