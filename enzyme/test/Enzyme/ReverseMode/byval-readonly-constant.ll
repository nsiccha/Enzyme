; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -enzyme-print-perf -S %s -o %t.ll 2>&1 | %FileCheck %s --check-prefix=PERF; %FileCheck %s < %t.ll; fi
;
; A struct passed by value (a byval argument, as the x86-64 C ABI passes a
; struct of more than 16 bytes) that the caller passes as constant and the
; callee only reads holds the caller's constant data. What the callee reads
; from it is inactive, as it is for a constant pointer argument (`const view&`).
; Here the view's data pointer is read after the callee links a fresh block,
; which may be null, into an active context. Alias analysis then cannot tell
; the stores into that block from the view, so activity analysis held the view
; active and gave it a shadow: a zeroed copy, whose data pointer is null.
; Reverse added the derivative of each element into that null pointer
; (segfault) and Forward read tangents through it.
; d/dx sum_i (w_i x_i)^2 = 2 w_i^2 x_i = [8, 36], and the weights stay [2, 3].
;
; The view's elements are reread in the reverse pass, as through a constant
; pointer argument, instead of being copied into the tape. (The context's list
; head is reloaded from memory the callee writes, and is cached.)
; PERF-NOT: %wi = load double
; PERF: Load may need caching {{.*}}%old = load ptr, ptr %ctx
; PERF-NOT: %wi = load double
;
target triple = "x86_64-unknown-linux-gnu"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

%view = type { ptr, i64 }

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)
declare noalias ptr @malloc(i64)

; r = w .* x in a block linked into ctx (ctx = { ptr first }); returns sum r .^ 2
define internal double @callee(ptr nocapture %ctx, ptr nocapture readonly byval(%view) align 8 %m, ptr nocapture readonly %x) noinline {
entry:
  %np = getelementptr inbounds %view, ptr %m, i64 0, i32 1
  %n = load i64, ptr %np
  %empty = icmp slt i64 %n, 1
  br i1 %empty, label %join, label %alloc

alloc:
  %bytes = shl i64 %n, 3
  %size = add i64 %bytes, 16
  %block = call noalias ptr @malloc(i64 %size)
  %rb = getelementptr inbounds i8, ptr %block, i64 16
  store ptr %rb, ptr %block
  %old = load ptr, ptr %ctx
  %next = getelementptr inbounds i8, ptr %block, i64 8
  store ptr %old, ptr %next
  store ptr %block, ptr %ctx
  br label %join

join:
  %r = phi ptr [ %rb, %alloc ], [ null, %entry ]
  %w = load ptr, ptr %m
  br label %fill

fill:
  %i = phi i64 [ 0, %join ], [ %i.next, %fill ]
  %wp = getelementptr inbounds double, ptr %w, i64 %i
  %wi = load double, ptr %wp
  %xp = getelementptr inbounds double, ptr %x, i64 %i
  %xi = load double, ptr %xp
  %ri = fmul double %wi, %xi
  %rp = getelementptr inbounds double, ptr %r, i64 %i
  store double %ri, ptr %rp
  %i.next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %sum, label %fill

sum:
  %j = phi i64 [ 0, %fill ], [ %j.next, %sum ]
  %acc = phi double [ 0.0, %fill ], [ %acc.next, %sum ]
  %rq = getelementptr inbounds double, ptr %r, i64 %j
  %rj = load double, ptr %rq
  %sq = fmul double %rj, %rj
  %acc.next = fadd double %acc, %sq
  %j.next = add nuw nsw i64 %j, 1
  %done2 = icmp eq i64 %j.next, %n
  br i1 %done2, label %exit, label %sum

exit:
  ret double %acc.next
}

define double @body(ptr %x, ptr %w, i64 %n) {
entry:
  %ctx = alloca ptr, align 8
  store ptr null, ptr %ctx
  %m = alloca %view, align 8
  store ptr %w, ptr %m
  %np = getelementptr inbounds %view, ptr %m, i64 0, i32 1
  store i64 %n, ptr %np
  %v = call double @callee(ptr %ctx, ptr byval(%view) align 8 %m, ptr %x)
  ret double %v
}

define i32 @main() {
  %x = alloca [2 x double]
  %dx = alloca [2 x double]
  %w = alloca [2 x double]
  %x1 = getelementptr inbounds double, ptr %x, i64 1
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %w1 = getelementptr inbounds double, ptr %w, i64 1
  store double 1.0, ptr %x
  store double 2.0, ptr %x1
  store double 2.0, ptr %w
  store double 3.0, ptr %w1
  store double 0.0, ptr %dx
  store double 0.0, ptr %dx1
  %r = call double (ptr, ...) @__enzyme_autodiff(ptr @body, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_const", i64 2)
  %d0 = load double, ptr %dx
  %d1 = load double, ptr %dx1
  %ok0 = fcmp oeq double %d0, 8.0
  %ok1 = fcmp oeq double %d1, 36.0
  store double 1.0, ptr %dx
  store double 0.0, ptr %dx1
  %f = call double (ptr, ...) @__enzyme_fwddiff(ptr @body, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w, metadata !"enzyme_const", i64 2)
  %okf = fcmp oeq double %f, 8.0
  %wv0 = load double, ptr %w
  %wv1 = load double, ptr %w1
  %okw0 = fcmp oeq double %wv0, 2.0
  %okw1 = fcmp oeq double %wv1, 3.0
  %a = and i1 %ok0, %ok1
  %b = and i1 %okf, %okw0
  %c = and i1 %a, %b
  %ok = and i1 %c, %okw1
  %exit = select i1 %ok, i32 0, i32 1
  ret i32 %exit
}

; The view gets no shadow copy, so nothing reads a shadow through it.
; CHECK-LABEL: define internal void @diffecallee(
; CHECK-NOT: %"m'ipa"
; CHECK: ret void
; CHECK-LABEL: define internal double @fwddiffecallee(
; CHECK-NOT: %"m'ipa"
; CHECK: ret double
