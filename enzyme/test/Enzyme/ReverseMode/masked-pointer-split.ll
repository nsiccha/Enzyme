; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli - | FileCheck %s; fi

; Two iterations read b then a, and restore the original pointer table.
; Repeating the masked load in reverse would add both contributions to db.
; CHECK: 2.000000 3.000000 0.000000
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"
@fmt = private constant [6 x i8] c"%.6f \00"
@o = global double 0.0
@d = global [3 x double] [double 1.0, double 1.5, double 2.0]
@s = global [3 x ptr] [ptr getelementptr (double, ptr @d, i64 0), ptr getelementptr (double, ptr @d, i64 1), ptr getelementptr (double, ptr @d, i64 2)]
@dd0 = global [3 x double] zeroinitializer
@ds0 = global [3 x ptr] [ptr getelementptr (double, ptr @dd0, i64 0), ptr getelementptr (double, ptr @dd0, i64 1), ptr getelementptr (double, ptr @dd0, i64 2)]
@do0 = global double 1.0
declare i32 @printf(ptr, ...)
declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)
declare <2 x ptr> @llvm.masked.load.v2p0.p0(ptr, i32, <2 x i1>, <2 x ptr>)
define void @f(ptr noalias %s, i64 %n, ptr noalias %out) noinline {
entry:
  %s0 = getelementptr inbounds ptr, ptr %s, i64 0
  %s1 = getelementptr inbounds ptr, ptr %s, i64 1
  %a = load ptr, ptr %s0
  br label %L
L:
  %i = phi i64 [ 0, %entry ], [ %i1, %L ]
  %acc = phi double [ 0.0, %entry ], [ %t0, %L ]
  %c0 = phi ptr [ %a, %entry ], [ %l0, %L ]
  %l0h = call <2 x ptr> @llvm.masked.load.v2p0.p0(ptr %s0, i32 8, <2 x i1> <i1 true, i1 true>, <2 x ptr> zeroinitializer)
  %l0 = extractelement <2 x ptr> %l0h, i64 1
  store ptr %c0, ptr %s1
  %x1 = load double, ptr %l0
  %x1a = fmul double %x1, %x1
  %t0 = fadd double %acc, %x1a
  %i1 = add nuw nsw i64 %i, 1
  %e = icmp eq i64 %i1, %n
  br i1 %e, label %exit, label %L
exit:
  store double %t0, ptr %out
  ret void
}
define i32 @main() {
  %tape = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_dup", ptr @s, ptr @ds0, metadata !"enzyme_const", i64 2, metadata !"enzyme_dup", ptr @o, ptr @do0)
  call void (...) @__enzyme_reverse(ptr @f, metadata !"enzyme_dup", ptr @s, ptr @ds0, metadata !"enzyme_const", i64 2, metadata !"enzyme_dup", ptr @o, ptr @do0, ptr %tape)
  %v0_0 = load double, ptr getelementptr (double, ptr @dd0, i64 0)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0_0)
  %v0_1 = load double, ptr getelementptr (double, ptr @dd0, i64 1)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0_1)
  %v0_2 = load double, ptr getelementptr (double, ptr @dd0, i64 2)
  call i32 (ptr, ...) @printf(ptr @fmt, double %v0_2)
  ret i32 0
}
