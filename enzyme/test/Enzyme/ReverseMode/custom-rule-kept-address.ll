; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; The augmented forward pass of a registered rule may keep the address of its
; input, as @kept_aug does, and read the input there in the reverse pass. Enzyme
; used to make a local variable again in the reverse pass, at another address,
; and the kept one belonged to memory that had been given back.
;
; @direct and @through (which hands its slot to a callee) are differentiated in
; split mode, @heaped has a slot of its own in each iteration of the function
; that Enzyme differentiates itself. In @looped and @unrolled several variables
; share a stack slot, as llvm.lifetime.start and end say. Each needs its own, in
; @looped one per iteration, or the rule finds what a later variable held. This
; also concerns a rule that keeps no address and reads the input through the one
; it receives in the reverse pass, as @seen_grad does in @unrolled, and a rule
; that finds the address in memory, as those of @inside do in @held. In @stored
; the memory with the address is kept for the reverse pass, so the slot that it
; points to is needed there too.
;
; @seen_grad needs no slot to outlive the forward pass, so @remade still makes
; its slot again in the reverse pass, and nothing is allocated for it.

@__enzyme_register_gradient_kept = global [3 x ptr] [ptr @kept, ptr @kept_aug, ptr @kept_grad]
@__enzyme_register_gradient_seen = global [3 x ptr] [ptr @seen, ptr @seen_aug, ptr @seen_grad]
@__enzyme_register_gradient_inside = global [3 x ptr] [ptr @inside, ptr @inside_aug, ptr @inside_grad]
@__enzyme_register_gradient_opaque = global [3 x ptr] [ptr @opaque, ptr @inside_aug, ptr @inside_grad]

@fmt = private unnamed_addr constant [10 x i8] c"%s %f %f\0A\00"
@.direct = private unnamed_addr constant [7 x i8] c"direct\00"
@.through = private unnamed_addr constant [8 x i8] c"through\00"
@.looped = private unnamed_addr constant [7 x i8] c"looped\00"
@.unrolled = private unnamed_addr constant [9 x i8] c"unrolled\00"
@.heaped = private unnamed_addr constant [7 x i8] c"heaped\00"
@.held = private unnamed_addr constant [5 x i8] c"held\00"
@.stored = private unnamed_addr constant [7 x i8] c"stored\00"
@.remade = private unnamed_addr constant [7 x i8] c"remade\00"

; out = s^2, by a rule that keeps the address of s
define void @kept(ptr nocapture readonly %s, ptr nocapture writeonly %out) #0 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  ret void
}

define internal ptr @kept_aug(ptr %s, ptr %ds, ptr %out, ptr %dout) #1 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  %tape = call ptr @malloc(i64 8)
  store ptr %s, ptr %tape, align 8
  ret ptr %tape
}

define internal void @kept_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) #1 {
entry:
  %ks = load ptr, ptr %tape, align 8
  call void @free(ptr %tape)
  %v = load double, ptr %ks, align 8
  %g = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %v2 = fmul double %v, 2.000000e+00
  %gv = fmul double %g, %v2
  %d = load double, ptr %ds, align 8
  %d1 = fadd double %d, %gv
  store double %d1, ptr %ds, align 8
  ret void
}

; out = s^2, by a rule that reads s again where the reverse pass is told it is
define void @seen(ptr nocapture readonly %s, ptr nocapture writeonly %out) #0 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  ret void
}

define internal ptr @seen_aug(ptr %s, ptr %ds, ptr %out, ptr %dout) #1 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  ret ptr null
}

define internal void @seen_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) #1 {
entry:
  %v = load double, ptr %s, align 8
  %g = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %v2 = fmul double %v, 2.000000e+00
  %gv = fmul double %g, %v2
  %d = load double, ptr %ds, align 8
  %d1 = fadd double %d, %gv
  store double %d1, ptr %ds, align 8
  ret void
}

; out = s^2, where in holds the address of s
define void @inside(ptr nocapture readonly %in, ptr nocapture writeonly %out) #0 {
entry:
  %s = load ptr, ptr %in, align 8
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  ret void
}

; The same as unoptimized code, of which Enzyme cannot tell that it does not keep
; in
define void @opaque(ptr %in, ptr %out) #1 {
entry:
  %copy = alloca ptr, align 8
  store ptr %in, ptr %copy, align 8
  %in1 = load ptr, ptr %copy, align 8
  %s = load ptr, ptr %in1, align 8
  %v = load double, ptr %s, align 8
  %m = fmul double %v, %v
  store double %m, ptr %out, align 8
  ret void
}

define internal ptr @inside_aug(ptr %in, ptr %din, ptr %out, ptr %dout) #1 {
entry:
  %s = load ptr, ptr %in, align 8
  %tape = call ptr @seen_aug(ptr %s, ptr null, ptr %out, ptr null)
  ret ptr %tape
}

define internal void @inside_grad(ptr %in, ptr %din, ptr %out, ptr %dout, ptr %tape) #1 {
entry:
  %s = load ptr, ptr %in, align 8
  %ds = load ptr, ptr %din, align 8
  call void @seen_grad(ptr %s, ptr %ds, ptr null, ptr %dout, ptr null)
  ret void
}

; (q[0] q[1])^2
define internal double @direct(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @kept(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal double @remade(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @seen(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal void @callee(ptr nocapture readonly %s, ptr nocapture writeonly %r) #0 {
entry:
  call void @kept(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  ret void
}

define internal double @through(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @callee(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

; 14 (q[0] q[1])^2
define internal double @looped(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %sum1, %loop ]
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %s)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %r)
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  %i1 = add nuw nsw i64 %i, 1
  %x = uitofp i64 %i1 to double
  %abx = fmul double %ab, %x
  store double %abx, ptr %s, align 8
  call void @kept(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  %sum1 = fadd double %sum, %v
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %r)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %s)
  %c = icmp eq i64 %i1, 3
  br i1 %c, label %exit, label %loop

exit:
  ret double %sum1
}

; (q[0] q[1])^2
define internal double @stored(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %in = alloca ptr, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  store ptr %s, ptr %in, align 8
  call void @opaque(ptr %in, ptr %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal ptr @same(ptr readnone %s) #2 {
entry:
  ret ptr %s
}

; 14 (q[0] q[1])^2
define internal double @held(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %in = alloca ptr, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %sum1, %loop ]
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %s)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %in)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %r)
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  %i1 = add nuw nsw i64 %i, 1
  %x = uitofp i64 %i1 to double
  %abx = fmul double %ab, %x
  store double %abx, ptr %s, align 8
  %p = call ptr @same(ptr %s)
  store ptr %p, ptr %in, align 8
  call void @inside(ptr nocapture readonly %in, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  %sum1 = fadd double %sum, %v
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %r)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %in)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %s)
  %c = icmp eq i64 %i1, 3
  br i1 %c, label %exit, label %loop

exit:
  ret double %sum1
}

; 14 (q[0] q[1])^2
define internal double @heaped(ptr nocapture readonly %q) #0 {
entry:
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i1, %loop ]
  %sum = phi double [ 0.000000e+00, %entry ], [ %sum1, %loop ]
  %s = call ptr @malloc(i64 8)
  %r = call ptr @malloc(i64 8)
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  %i1 = add nuw nsw i64 %i, 1
  %x = uitofp i64 %i1 to double
  %abx = fmul double %ab, %x
  store double %abx, ptr %s, align 8
  call void @kept(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  %sum1 = fadd double %sum, %v
  call void @free(ptr %r)
  call void @free(ptr %s)
  %c = icmp eq i64 %i1, 3
  br i1 %c, label %exit, label %loop

exit:
  ret double %sum1
}

; 5 (q[0] q[1])^2
define internal double @unrolled(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %s)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %r)
  store double %ab, ptr %s, align 8
  call void @seen(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %r)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %s)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %s)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %r)
  %ab2 = fmul double %ab, 2.000000e+00
  store double %ab2, ptr %s, align 8
  call void @seen(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %w = load double, ptr %r, align 8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %r)
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %s)
  %sum = fadd double %v, %w
  ret double %sum
}

define double @fdirect(ptr %q) {
entry:
  %v = call double @direct(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fthrough(ptr %q) {
entry:
  %v = call double @through(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @flooped(ptr %q) {
entry:
  %v = call double @looped(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @funrolled(ptr %q) {
entry:
  %v = call double @unrolled(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fheld(ptr %q) {
entry:
  %v = call double @held(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fstored(ptr %q) {
entry:
  %v = call double @stored(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fremade(ptr %q) {
entry:
  %v = call double @remade(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define i32 @main() {
entry:
  %q = alloca [2 x double], align 8
  %dq = alloca [2 x double], align 8
  store double 2.000000e+00, ptr %q, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  store double 5.000000e+00, ptr %q1, align 8
  %dq1 = getelementptr inbounds double, ptr %dq, i64 1

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %direct = call double (...) @__enzyme_autodiff(ptr nonnull @fdirect, ptr %q, ptr %dq)
  %direct0 = load double, ptr %dq, align 8
  %direct1 = load double, ptr %dq1, align 8
  %pdirect = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.direct, double %direct0, double %direct1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %through = call double (...) @__enzyme_autodiff(ptr nonnull @fthrough, ptr %q, ptr %dq)
  %through0 = load double, ptr %dq, align 8
  %through1 = load double, ptr %dq1, align 8
  %pthrough = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.through, double %through0, double %through1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %looped = call double (...) @__enzyme_autodiff(ptr nonnull @flooped, ptr %q, ptr %dq)
  %looped0 = load double, ptr %dq, align 8
  %looped1 = load double, ptr %dq1, align 8
  %plooped = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.looped, double %looped0, double %looped1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %unrolled = call double (...) @__enzyme_autodiff(ptr nonnull @funrolled, ptr %q, ptr %dq)
  %unrolled0 = load double, ptr %dq, align 8
  %unrolled1 = load double, ptr %dq1, align 8
  %punrolled = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.unrolled, double %unrolled0, double %unrolled1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %heaped = call double (...) @__enzyme_autodiff(ptr nonnull @heaped, ptr %q, ptr %dq)
  %heaped0 = load double, ptr %dq, align 8
  %heaped1 = load double, ptr %dq1, align 8
  %pheaped = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.heaped, double %heaped0, double %heaped1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %held = call double (...) @__enzyme_autodiff(ptr nonnull @fheld, ptr %q, ptr %dq)
  %held0 = load double, ptr %dq, align 8
  %held1 = load double, ptr %dq1, align 8
  %pheld = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.held, double %held0, double %held1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %stored = call double (...) @__enzyme_autodiff(ptr nonnull @fstored, ptr %q, ptr %dq)
  %stored0 = load double, ptr %dq, align 8
  %stored1 = load double, ptr %dq1, align 8
  %pstored = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.stored, double %stored0, double %stored1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %remade = call double (...) @__enzyme_autodiff(ptr nonnull @fremade, ptr %q, ptr %dq)
  %remade0 = load double, ptr %dq, align 8
  %remade1 = load double, ptr %dq1, align 8
  %premade = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.remade, double %remade0, double %remade1)
  ret i32 0
}

declare double @__enzyme_autodiff(...)
declare ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare void @llvm.lifetime.start.p0(i64, ptr nocapture)
declare void @llvm.lifetime.end.p0(i64, ptr nocapture)

attributes #0 = { noinline nounwind }
attributes #1 = { noinline nounwind optnone }
attributes #2 = { noinline nounwind readnone willreturn }

; The slot whose address is kept comes back from the tape and is freed after the
; rule has read it.
;
; CHECK: define internal void @diffedirect(
; CHECK: [[S:%(s|malloccall)]] = extractvalue {{.*}} %tapeArg
; CHECK: call void @kept_grad(ptr {{[^%]*}}[[S]],
; CHECK: call void @free(ptr {{[^%]*}}[[S]])
; CHECK: ret void

; CHECK: define internal {{.*}} @augmented_stored(
; CHECK: [[S:%(s|malloccall)]] = {{.*}}call {{.*}}ptr @malloc(i64 8)
; CHECK: define internal void @diffestored(
; CHECK: call void @inside_grad(
; CHECK: call void @free(ptr {{[^%]*}}[[S]])
; CHECK: ret void

; CHECK: define internal {{.*}} @augmented_remade(
; CHECK: [[S:%(s|malloccall)]] = alloca double
; CHECK: call ptr @seen_aug(ptr {{[^%]*}}[[S]],
; CHECK: define internal void @differemade(
; CHECK: [[S:%(s|malloccall)]] = alloca double
; CHECK: call void @seen_grad(ptr {{[^%]*}}[[S]],

; With p = q0 q1 = 10: f = p^4, (14 p^2)^2 in @looped and @held, (5 p^2)^2 in
; @unrolled, and 14 p^2 in @heaped.
; EXEC: direct 20000.000000 8000.000000
; EXEC-NEXT: through 20000.000000 8000.000000
; EXEC-NEXT: looped 3920000.000000 1568000.000000
; EXEC-NEXT: unrolled 500000.000000 200000.000000
; EXEC-NEXT: heaped 1400.000000 560.000000
; EXEC-NEXT: held 3920000.000000 1568000.000000
; EXEC-NEXT: stored 20000.000000 8000.000000
; EXEC-NEXT: remade 20000.000000 8000.000000
