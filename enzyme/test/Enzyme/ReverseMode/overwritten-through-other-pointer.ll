; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; Each round of a loop reads one of two buffers and writes the other. A later
; round overwrites what was read, through the other pointer, so the reverse pass
; needs a copy of it. Alias analysis says that the two pointers never alias. That
; is only true within one round, and the values were not kept: the derivatives
; were wrong without a warning.
;  - @swapped swaps the pointers of the two buffers after each round.
;  - @selected selects both pointers with one condition.
;  - @copied writes with a memcpy, and @called in a function.
; Each derivative is printed for one direction and then for two.

; CHECK: swapped: 448 1024 | 448 1024 | 448 1024
; CHECK-NEXT: selected: 59 200 | 59 200 | 59 200
; CHECK-NEXT: copied: 59 40 | 59 40 | 59 40
; CHECK-NEXT: called: 59 200 | 59 200 | 59 200

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@rounds = internal global i64 3
@swapped.text = private constant [32 x i8] c"swapped: %g %g | %g %g | %g %g\0A\00"
@selected.text = private constant [33 x i8] c"selected: %g %g | %g %g | %g %g\0A\00"
@copied.text = private constant [31 x i8] c"copied: %g %g | %g %g | %g %g\0A\00"
@called.text = private constant [31 x i8] c"called: %g %g | %g %g | %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @llvm.memcpy.p0.p0.i64(ptr nocapture writeonly, ptr nocapture readonly, i64, i1)
declare void @__enzyme_autodiff(...)

define internal double @swapped(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %q, %round ]
  %q = phi ptr [ %b, %entry ], [ %p, %round ]
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  store double %w, ptr %q, align 8
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  %r = load double, ptr %q, align 8
  ret double %r
}

define internal double @selected(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %odd = trunc i64 %t to i1
  %p = select i1 %odd, ptr %a, ptr %b
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  %r.next = fadd double %r, %w
  %q = select i1 %odd, ptr %b, ptr %a
  %y = load double, ptr %x1, align 8
  %new = fmul double %y, 5.0
  store double %new, ptr %q, align 8
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define internal double @copied(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %odd = trunc i64 %t to i1
  %p = select i1 %odd, ptr %a, ptr %b
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  %r.next = fadd double %r, %w
  %q = select i1 %odd, ptr %b, ptr %a
  call void @llvm.memcpy.p0.p0.i64(ptr align 8 %q, ptr align 8 %x1, i64 8, i1 false)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define internal void @put(ptr nocapture writeonly %q, double %v) noinline nounwind willreturn argmemonly {
  store double %v, ptr %q, align 8
  ret void
}

define internal double @called(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %r = phi double [ 0.0, %entry ], [ %r.next, %round ]
  %odd = trunc i64 %t to i1
  %p = select i1 %odd, ptr %a, ptr %b
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %w = fmul double %vv, %s
  %r.next = fadd double %r, %w
  %q = select i1 %odd, ptr %b, ptr %a
  %y = load double, ptr %x1, align 8
  %new = fmul double %y, 5.0
  call void @put(ptr %q, double %new)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  ret double %r.next
}

define i32 @main() {
  %x = alloca [2 x double], align 16
  %a = alloca double, align 8
  %b = alloca double, align 8
  %dx0 = alloca [2 x double], align 16
  %dx1 = alloca [2 x double], align 16
  %dx2 = alloca [2 x double], align 16
  %da0 = alloca [2 x double], align 16
  %da1 = alloca [2 x double], align 16
  %da2 = alloca [2 x double], align 16
  %db0 = alloca [2 x double], align 16
  %db1 = alloca [2 x double], align 16
  %db2 = alloca [2 x double], align 16
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %second0 = getelementptr inbounds double, ptr %dx0, i64 1
  %second1 = getelementptr inbounds double, ptr %dx1, i64 1
  %second2 = getelementptr inbounds double, ptr %dx2, i64 1
  store double 2.0, ptr %x, align 8
  store double 1.0, ptr %x1, align 8
  store [2 x double] zeroinitializer, ptr %dx0, align 16
  store [2 x double] zeroinitializer, ptr %da0, align 16
  store [2 x double] zeroinitializer, ptr %db0, align 16
  store [2 x double] zeroinitializer, ptr %dx1, align 16
  store [2 x double] zeroinitializer, ptr %da1, align 16
  store [2 x double] zeroinitializer, ptr %db1, align 16
  store [2 x double] zeroinitializer, ptr %dx2, align 16
  store [2 x double] zeroinitializer, ptr %da2, align 16
  store [2 x double] zeroinitializer, ptr %db2, align 16
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @swapped, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @swapped, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %swapped.x0 = load double, ptr %dx0, align 8
  %swapped.y0 = load double, ptr %da0, align 8
  %swapped.x1 = load double, ptr %dx1, align 8
  %swapped.y1 = load double, ptr %da1, align 8
  %swapped.x2 = load double, ptr %dx2, align 8
  %swapped.y2 = load double, ptr %da2, align 8
  call i32 (ptr, ...) @printf(ptr @swapped.text, double %swapped.x0, double %swapped.y0, double %swapped.x1, double %swapped.y1, double %swapped.x2, double %swapped.y2)
  store double 1.0, ptr %x1, align 8
  store [2 x double] zeroinitializer, ptr %dx0, align 16
  store [2 x double] zeroinitializer, ptr %da0, align 16
  store [2 x double] zeroinitializer, ptr %db0, align 16
  store [2 x double] zeroinitializer, ptr %dx1, align 16
  store [2 x double] zeroinitializer, ptr %da1, align 16
  store [2 x double] zeroinitializer, ptr %db1, align 16
  store [2 x double] zeroinitializer, ptr %dx2, align 16
  store [2 x double] zeroinitializer, ptr %da2, align 16
  store [2 x double] zeroinitializer, ptr %db2, align 16
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @selected, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @selected, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %selected.x0 = load double, ptr %dx0, align 8
  %selected.y0 = load double, ptr %second0, align 8
  %selected.x1 = load double, ptr %dx1, align 8
  %selected.y1 = load double, ptr %second1, align 8
  %selected.x2 = load double, ptr %dx2, align 8
  %selected.y2 = load double, ptr %second2, align 8
  call i32 (ptr, ...) @printf(ptr @selected.text, double %selected.x0, double %selected.y0, double %selected.x1, double %selected.y1, double %selected.x2, double %selected.y2)
  store double 5.0, ptr %x1, align 8
  store [2 x double] zeroinitializer, ptr %dx0, align 16
  store [2 x double] zeroinitializer, ptr %da0, align 16
  store [2 x double] zeroinitializer, ptr %db0, align 16
  store [2 x double] zeroinitializer, ptr %dx1, align 16
  store [2 x double] zeroinitializer, ptr %da1, align 16
  store [2 x double] zeroinitializer, ptr %db1, align 16
  store [2 x double] zeroinitializer, ptr %dx2, align 16
  store [2 x double] zeroinitializer, ptr %da2, align 16
  store [2 x double] zeroinitializer, ptr %db2, align 16
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @copied, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @copied, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %copied.x0 = load double, ptr %dx0, align 8
  %copied.y0 = load double, ptr %second0, align 8
  %copied.x1 = load double, ptr %dx1, align 8
  %copied.y1 = load double, ptr %second1, align 8
  %copied.x2 = load double, ptr %dx2, align 8
  %copied.y2 = load double, ptr %second2, align 8
  call i32 (ptr, ...) @printf(ptr @copied.text, double %copied.x0, double %copied.y0, double %copied.x1, double %copied.y1, double %copied.x2, double %copied.y2)
  store double 1.0, ptr %x1, align 8
  store [2 x double] zeroinitializer, ptr %dx0, align 16
  store [2 x double] zeroinitializer, ptr %da0, align 16
  store [2 x double] zeroinitializer, ptr %db0, align 16
  store [2 x double] zeroinitializer, ptr %dx1, align 16
  store [2 x double] zeroinitializer, ptr %da1, align 16
  store [2 x double] zeroinitializer, ptr %db1, align 16
  store [2 x double] zeroinitializer, ptr %dx2, align 16
  store [2 x double] zeroinitializer, ptr %da2, align 16
  store [2 x double] zeroinitializer, ptr %db2, align 16
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @called, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @called, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %called.x0 = load double, ptr %dx0, align 8
  %called.y0 = load double, ptr %second0, align 8
  %called.x1 = load double, ptr %dx1, align 8
  %called.y1 = load double, ptr %second1, align 8
  %called.x2 = load double, ptr %dx2, align 8
  %called.y2 = load double, ptr %second2, align 8
  call i32 (ptr, ...) @printf(ptr @called.text, double %called.x0, double %called.y0, double %called.x1, double %called.y1, double %called.x2, double %called.y2)
  ret i32 0
}
