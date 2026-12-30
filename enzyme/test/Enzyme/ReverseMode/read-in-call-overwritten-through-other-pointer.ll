; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | %lli - | FileCheck %s; fi

; As in overwritten-through-other-pointer.ll, each round of a loop reads one of
; two buffers and writes the other, but here a function reads the buffer. What it
; read has to be kept too, and a later write must not move into the reverse pass.
;  - @stepped reads and writes in one function, and then swaps the pointers.
;  - @computed reads in a function and stores the result, and then swaps them.
;  - @selected selects both pointers with one condition. It reads in one function
;    and writes in another one.
; Each derivative is printed for one direction and then for two.

; CHECK: stepped: 448 1024 | 448 1024 | 448 1024
; CHECK-NEXT: computed: 448 1024 | 448 1024 | 448 1024
; CHECK-NEXT: selected: 59 200 | 59 200 | 59 200

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@rounds = internal global i64 3
@stepped.text = private constant [32 x i8] c"stepped: %g %g | %g %g | %g %g\0A\00"
@computed.text = private constant [33 x i8] c"computed: %g %g | %g %g | %g %g\0A\00"
@selected.text = private constant [33 x i8] c"selected: %g %g | %g %g | %g %g\0A\00"

declare i32 @printf(ptr, ...)
declare void @__enzyme_autodiff(...)

define internal void @step(ptr noalias nocapture writeonly %q, ptr noalias nocapture readonly %p, ptr noalias nocapture readonly %x) noinline nofree nosync nounwind willreturn argmemonly {
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  %s = load double, ptr %x, align 8
  %w = fmul double %vv, %s
  store double %w, ptr %q, align 8
  ret void
}

define internal double @get(ptr nocapture readonly %p) noinline nofree nosync nounwind willreturn argmemonly readonly {
  %v = load double, ptr %p, align 8
  %vv = fmul double %v, %v
  ret double %vv
}

define internal void @put(ptr nocapture writeonly %q, double %v) noinline nofree nosync nounwind willreturn argmemonly {
  store double %v, ptr %q, align 8
  ret void
}

define internal double @stepped(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %q, %round ]
  %q = phi ptr [ %b, %entry ], [ %p, %round ]
  call void @step(ptr %q, ptr %p, ptr %x)
  %t.next = add nuw nsw i64 %t, 1
  %done = icmp eq i64 %t.next, %n
  br i1 %done, label %exit, label %round

exit:
  %r = load double, ptr %q, align 8
  ret double %r
}

define internal double @computed(ptr noalias %x, ptr noalias %a, ptr noalias %b) noinline {
entry:
  %n = load i64, ptr @rounds, align 8
  %s = load double, ptr %x, align 8
  br label %round

round:
  %t = phi i64 [ 0, %entry ], [ %t.next, %round ]
  %p = phi ptr [ %a, %entry ], [ %q, %round ]
  %q = phi ptr [ %b, %entry ], [ %p, %round ]
  %vv = call double @get(ptr %p)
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
  %vv = call double @get(ptr %p)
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
  call void (...) @__enzyme_autodiff(ptr @stepped, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @stepped, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %stepped.x0 = load double, ptr %dx0, align 8
  %stepped.y0 = load double, ptr %da0, align 8
  %stepped.x1 = load double, ptr %dx1, align 8
  %stepped.y1 = load double, ptr %da1, align 8
  %stepped.x2 = load double, ptr %dx2, align 8
  %stepped.y2 = load double, ptr %da2, align 8
  call i32 (ptr, ...) @printf(ptr @stepped.text, double %stepped.x0, double %stepped.y0, double %stepped.x1, double %stepped.y1, double %stepped.x2, double %stepped.y2)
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
  call void (...) @__enzyme_autodiff(ptr @computed, metadata !"enzyme_dup", ptr %x, ptr %dx0, metadata !"enzyme_dup", ptr %a, ptr %da0, metadata !"enzyme_dup", ptr %b, ptr %db0)
  store double 1.0, ptr %a, align 8
  store double 3.0, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @computed, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx1, ptr %dx2, metadata !"enzyme_dup", ptr %a, ptr %da1, ptr %da2, metadata !"enzyme_dup", ptr %b, ptr %db1, ptr %db2)
  %computed.x0 = load double, ptr %dx0, align 8
  %computed.y0 = load double, ptr %da0, align 8
  %computed.x1 = load double, ptr %dx1, align 8
  %computed.y1 = load double, ptr %da1, align 8
  %computed.x2 = load double, ptr %dx2, align 8
  %computed.y2 = load double, ptr %da2, align 8
  call i32 (ptr, ...) @printf(ptr @computed.text, double %computed.x0, double %computed.y0, double %computed.x1, double %computed.y1, double %computed.x2, double %computed.y2)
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
  ret i32 0
}
