; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-julia-addr-load -passes=enzyme -S -o %t && FileCheck %s < %t && %lli %t; fi

; The reverse pass rebuilds the memory of %next, %mark and %slot in each
; iteration and holds it for that iteration only. A phi in the loop header that
; needs what the previous iteration loaded from it can therefore not be
; computed again: the load would read the memory of the current iteration,
; possibly before it is written. The forward pass has to keep the phi, or its
; shadow, instead. The zero-filled allocator makes the wrong read
; deterministic.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"
target triple = "x86_64-linux-gnu"

declare noalias ptr @calloc(i64, i64)
declare void @llvm.lifetime.start.p0(i64, ptr)
declare void @llvm.lifetime.end.p0(i64, ptr)

define noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr %task, i64 %size, ptr addrspace(10) %type) noinline {
  %allocation = call ptr @calloc(i64 1, i64 %size)
  %result = addrspacecast ptr %allocation to ptr addrspace(10)
  ret ptr addrspace(10) %result
}

; Keeps the stack slots in memory.
define void @look(ptr nocapture readonly %p) noinline nounwind readonly "enzyme_inactive" {
  ret void
}

; The length of the next iteration is loaded from an object of this one.
define double @object(double %x, i64 %n, i64 %steps) {
entry:
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %exitinner]
  %len = phi i64 [%n, %entry], [%nextlen, %exitinner]
  %total = phi double [0.0, %entry], [%totalnext, %exitinner]
  %next = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) null)
  store i64 %len, ptr addrspace(10) %next
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exitinner, label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %partial = phi double [0.0, %outer], [%pnext, %inner]
  %term = fmul double %x, %x
  %pnext = fadd double %partial, %term
  %jnext = add i64 %j, 1
  %done = icmp eq i64 %jnext, %len
  br i1 %done, label %exitinner, label %inner
exitinner:
  %value = phi double [0.0, %outer], [%pnext, %inner]
  %totalnext = fadd double %total, %value
  %stored = load i64, ptr addrspace(10) %next
  %nextlen = add i64 %stored, 1
  %inext = add i64 %i, 1
  %finished = icmp eq i64 %inext, %steps
  br i1 %finished, label %exit, label %outer
exit:
  ret double %totalnext
}

; What is loaded only decides which branch the next length comes from.
define double @branch(double %x, i64 %n, i64 %steps) {
entry:
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %latch]
  %len = phi i64 [%n, %entry], [%nextlen, %latch]
  %total = phi double [0.0, %entry], [%totalnext, %latch]
  %inext = add i64 %i, 1
  %mark = call noalias nonnull ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) null)
  store i64 %inext, ptr addrspace(10) %mark
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exitinner, label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %partial = phi double [0.0, %outer], [%pnext, %inner]
  %term = fmul double %x, %x
  %pnext = fadd double %partial, %term
  %jnext = add i64 %j, 1
  %done = icmp eq i64 %jnext, %len
  br i1 %done, label %exitinner, label %inner
exitinner:
  %value = phi double [0.0, %outer], [%pnext, %inner]
  %totalnext = fadd double %total, %value
  %stored = load i64, ptr addrspace(10) %mark
  %known = icmp eq i64 %stored, %inext
  br i1 %known, label %grow, label %jump
grow:
  %grown = add i64 %n, %inext
  br label %latch
jump:
  %jumped = add i64 %n, 100
  br label %latch
latch:
  %nextlen = phi i64 [%grown, %grow], [%jumped, %jump]
  %finished = icmp eq i64 %inext, %steps
  br i1 %finished, label %exit, label %outer
exit:
  ret double %totalnext
}

; The length goes through a stack slot that lives for one iteration.
define double @stack(double %x, i64 %n, i64 %steps) {
entry:
  %slot = alloca i64
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %exitinner]
  %len = phi i64 [%n, %entry], [%nextlen, %exitinner]
  %total = phi double [0.0, %entry], [%totalnext, %exitinner]
  call void @llvm.lifetime.start.p0(i64 8, ptr %slot)
  store i64 %len, ptr %slot
  call void @look(ptr %slot)
  %empty = icmp eq i64 %len, 0
  br i1 %empty, label %exitinner, label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %partial = phi double [0.0, %outer], [%pnext, %inner]
  %term = fmul double %x, %x
  %pnext = fadd double %partial, %term
  %jnext = add i64 %j, 1
  %done = icmp eq i64 %jnext, %len
  br i1 %done, label %exitinner, label %inner
exitinner:
  %value = phi double [0.0, %outer], [%pnext, %inner]
  %totalnext = fadd double %total, %value
  %stored = load i64, ptr %slot
  %nextlen = add i64 %stored, 1
  call void @llvm.lifetime.end.p0(i64 8, ptr %slot)
  %inext = add i64 %i, 1
  %finished = icmp eq i64 %inext, %steps
  br i1 %finished, label %exit, label %outer
exit:
  ret double %totalnext
}

; So does a pointer to active memory, and its shadow through the shadow slot.
define double @pointer(ptr noalias %x, i64 %steps) {
entry:
  %slot = alloca ptr
  br label %loop
loop:
  %i = phi i64 [0, %entry], [%inext, %loop]
  %p = phi ptr [%x, %entry], [%pnext, %loop]
  %total = phi double [0.0, %entry], [%totalnext, %loop]
  call void @llvm.lifetime.start.p0(i64 8, ptr %slot)
  store ptr %p, ptr %slot, !tbaa !1
  call void @look(ptr %slot)
  %v = load double, ptr %p, !tbaa !4
  %square = fmul double %v, %v
  %totalnext = fadd double %total, %square
  %stored = load ptr, ptr %slot, !tbaa !1
  %pnext = getelementptr inbounds double, ptr %stored, i64 1
  call void @llvm.lifetime.end.p0(i64 8, ptr %slot)
  %inext = add nuw nsw i64 %i, 1
  %finished = icmp eq i64 %inext, %steps
  br i1 %finished, label %exit, label %loop
exit:
  ret double %totalnext
}

; Here the loop of the phi %k runs within one iteration of the loop that
; rebuilds %table, so %k can be loaded again and needs no cache.
define double @within(ptr noalias %x, i64 %n, i64 %steps) {
entry:
  %table = alloca [2 x i64]
  %second = getelementptr inbounds [2 x i64], ptr %table, i64 0, i64 1
  br label %outer
outer:
  %i = phi i64 [0, %entry], [%inext, %exitinner]
  %total = phi double [0.0, %entry], [%totalnext, %exitinner]
  call void @llvm.lifetime.start.p0(i64 16, ptr %table)
  store i64 1, ptr %table
  store i64 %i, ptr %second
  call void @look(ptr %table)
  br label %inner
inner:
  %j = phi i64 [0, %outer], [%jnext, %inner]
  %k = phi i64 [0, %outer], [%knext, %inner]
  %partial = phi double [0.0, %outer], [%pnext, %inner]
  %from = getelementptr inbounds double, ptr %x, i64 %k
  %v = load double, ptr %from
  %square = fmul double %v, %v
  %pnext = fadd double %partial, %square
  %parity = and i64 %j, 1
  %entry.k = getelementptr inbounds [2 x i64], ptr %table, i64 0, i64 %parity
  %knext = load i64, ptr %entry.k
  %jnext = add i64 %j, 1
  %done = icmp eq i64 %jnext, %n
  br i1 %done, label %exitinner, label %inner
exitinner:
  %totalnext = fadd double %total, %pnext
  call void @llvm.lifetime.end.p0(i64 16, ptr %table)
  %inext = add i64 %i, 1
  %finished = icmp eq i64 %inext, %steps
  br i1 %finished, label %exit, label %outer
exit:
  ret double %totalnext
}

declare double @__enzyme_autodiff(...)
declare void @__enzyme_autodiff_pointer(...)
declare { ptr, double } @__enzyme_augmentfwd(...)
declare { double } @__enzyme_reverse(...)
declare void @__enzyme_reverse_pointer(...)

define i1 @lengths(double %x, i64 %n, i64 %steps) {
  %object = call double (...) @__enzyme_autodiff(ptr @object, double %x, i64 %n, i64 %steps)
  %branch = call double (...) @__enzyme_autodiff(ptr @branch, double %x, i64 %n, i64 %steps)
  %stack = call double (...) @__enzyme_autodiff(ptr @stack, double %x, i64 %n, i64 %steps)
  ; d/dx sum(i=0..steps-1, (n+i)*x*x)
  %base = mul i64 %n, %steps
  %less = sub i64 %steps, 1
  %product = mul i64 %steps, %less
  %triangle = lshr i64 %product, 1
  %count = add i64 %base, %triangle
  %number = uitofp i64 %count to double
  %twice = fmul double %x, 2.0
  %expected = fmul double %number, %twice
  %okobject = fcmp oeq double %object, %expected
  %okbranch = fcmp oeq double %branch, %expected
  %okstack = fcmp oeq double %stack, %expected
  %both = and i1 %okobject, %okbranch
  %combined = and i1 %both, %okstack

  %object.fwd = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @object, double %x, i64 %n, i64 %steps)
  %object.tape = extractvalue { ptr, double } %object.fwd, 0
  %object.rev = call { double } (...) @__enzyme_reverse(ptr @object, double %x, i64 %n, i64 %steps, double 1.0, ptr %object.tape)
  %object.split = extractvalue { double } %object.rev, 0
  %branch.fwd = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @branch, double %x, i64 %n, i64 %steps)
  %branch.tape = extractvalue { ptr, double } %branch.fwd, 0
  %branch.rev = call { double } (...) @__enzyme_reverse(ptr @branch, double %x, i64 %n, i64 %steps, double 1.0, ptr %branch.tape)
  %branch.split = extractvalue { double } %branch.rev, 0
  %stack.fwd = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @stack, double %x, i64 %n, i64 %steps)
  %stack.tape = extractvalue { ptr, double } %stack.fwd, 0
  %stack.rev = call { double } (...) @__enzyme_reverse(ptr @stack, double %x, i64 %n, i64 %steps, double 1.0, ptr %stack.tape)
  %stack.split = extractvalue { double } %stack.rev, 0
  %oksplitobject = fcmp oeq double %object.split, %expected
  %oksplitbranch = fcmp oeq double %branch.split, %expected
  %oksplitstack = fcmp oeq double %stack.split, %expected
  %splitboth = and i1 %oksplitobject, %oksplitbranch
  %split = and i1 %splitboth, %oksplitstack
  %all = and i1 %combined, %split
  ret i1 %all
}

; Whether the gradient of the sum of steps squares at x = 1, 2, 3, 4 is right.
define i1 @pointers(i64 %steps, i1 %split) {
entry:
  %x = alloca [4 x double]
  %dx = alloca [4 x double]
  br label %fill
fill:
  %k = phi i64 [0, %entry], [%knext, %fill]
  %knext = add i64 %k, 1
  %xk = uitofp i64 %knext to double
  %xp = getelementptr inbounds [4 x double], ptr %x, i64 0, i64 %k
  %dxp = getelementptr inbounds [4 x double], ptr %dx, i64 0, i64 %k
  store double %xk, ptr %xp
  store double 0.0, ptr %dxp
  %filled = icmp eq i64 %knext, 4
  br i1 %filled, label %differentiate, label %fill
differentiate:
  br i1 %split, label %passes, label %combined
combined:
  call void (...) @__enzyme_autodiff_pointer(ptr @pointer, ptr %x, ptr %dx, i64 %steps)
  br label %checks
passes:
  %fwd = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @pointer, ptr %x, ptr %dx, i64 %steps)
  %tape = extractvalue { ptr, double } %fwd, 0
  call void (...) @__enzyme_reverse_pointer(ptr @pointer, ptr %x, ptr %dx, i64 %steps, double 1.0, ptr %tape)
  br label %checks
checks:
  br label %check
check:
  %c = phi i64 [0, %checks], [%cnext, %check]
  %good = phi i1 [true, %checks], [%goodnext, %check]
  %cnext = add i64 %c, 1
  %used = icmp ult i64 %c, %steps
  %twice = mul i64 %cnext, 2
  %slope = uitofp i64 %twice to double
  %expected = select i1 %used, double %slope, double 0.0
  %dxc = getelementptr inbounds [4 x double], ptr %dx, i64 0, i64 %c
  %actual = load double, ptr %dxc
  %same = fcmp oeq double %actual, %expected
  %goodnext = and i1 %good, %same
  %checked = icmp eq i64 %cnext, 4
  br i1 %checked, label %exit, label %check
exit:
  ret i1 %goodnext
}

define void @dwithin(ptr %x, ptr %dx, i64 %n, i64 %steps) {
  call void (...) @__enzyme_autodiff_pointer(ptr @within, ptr %x, ptr %dx, i64 %n, i64 %steps)
  ret void
}

define i32 @main() {
entry:
  br label %sizes
sizes:
  %n = phi i64 [0, %entry], [%nnext, %sizesnext]
  br label %counts
counts:
  %steps = phi i64 [1, %sizes], [%snext, %valid]
  %oklengths = call i1 @lengths(double 2.0, i64 %n, i64 %steps)
  %okcombined = call i1 @pointers(i64 %steps, i1 false)
  %oksplit = call i1 @pointers(i64 %steps, i1 true)
  %okpointers = and i1 %okcombined, %oksplit
  %ok = and i1 %oklengths, %okpointers
  br i1 %ok, label %valid, label %fail
valid:
  %snext = add i64 %steps, 1
  %sdone = icmp eq i64 %snext, 5
  br i1 %sdone, label %sizesnext, label %counts
sizesnext:
  %nnext = add i64 %n, 1
  %ndone = icmp eq i64 %nnext, 4
  br i1 %ndone, label %pass, label %sizes
pass:
  ret i32 0
fail:
  ret i32 1
}

!1 = !{!2, !2, i64 0}
!2 = !{!"any pointer", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
!4 = !{!5, !5, i64 0}
!5 = !{!"double", !3, i64 0}

; CHECK-LABEL: define internal {{.*}} @diffeobject(
; CHECK: %len_cache = alloca ptr
; CHECK-NOT: %nextlen_unwrap
; CHECK: {{^}}}

; CHECK-LABEL: define internal {{.*}} @diffebranch(
; CHECK: %len_cache = alloca ptr
; CHECK-NOT: %grown_unwrap
; CHECK: {{^}}}

; CHECK-LABEL: define internal {{.*}} @diffestack(
; CHECK: %len_cache = alloca ptr
; CHECK-NOT: %nextlen_unwrap
; CHECK: {{^}}}

; One cache for the pointer and one for its shadow.
; CHECK-LABEL: define internal {{.*}} @diffepointer(
; CHECK: %p_cache = alloca ptr
; CHECK: %_cache = alloca ptr
; CHECK-NOT: %"pnext'ipg_unwrap{{[0-9]*}}" =
; CHECK: {{^}}}

; CHECK-LABEL: define internal {{.*}} @diffewithin(
; CHECK-NOT: %k_cache
; CHECK: %knext_unwrap = load i64, ptr %entry.k_unwrap
; CHECK: {{^}}}
