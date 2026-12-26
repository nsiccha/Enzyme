; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; A registered rule receives the shadow of a pointer in its augmented forward
; pass too. @scaled_aug below does what such a rule may do with it: it compares
; the shadow with the primal to see whether the argument is constant, and keeps
; both shadow addresses for the reverse pass.
;
; The arguments are stack slots of floats that never leave @direct, @through and
; @looped. Enzyme used to make their shadows only in the reverse pass (split
; mode), or in the reverse loop (combined mode, @looped), and passed undef to
; the augmented forward pass. In @through the rule gets the slots from a callee.
;
; @looked_aug only compares its shadows. It cannot tell the shadow the reverse
; pass uses from another one, so in @compared each pass has its own on the stack
; and nothing is allocated for the tape. The same holds for @tabled, whose rule
; returns its tape in memory: Enzyme registers a wrapper of that rule between
; the two passes, and both have to treat the shadow alike.
;
; @plain calls no rule. Its slot goes to a function that returns a number, which
; is not an address that a rule could get.

@__enzyme_register_gradient_scaled = global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_grad]
@__enzyme_register_gradient_looked = global [3 x ptr] [ptr @looked, ptr @looked_aug, ptr @looked_grad]
@__enzyme_register_gradient_table = global [3 x ptr] [ptr @table, ptr @table_aug, ptr @table_grad]

@fmt = private unnamed_addr constant [10 x i8] c"%s %f %f\0A\00"
@.direct = private unnamed_addr constant [7 x i8] c"direct\00"
@.through = private unnamed_addr constant [8 x i8] c"through\00"
@.looped = private unnamed_addr constant [7 x i8] c"looped\00"
@.compared = private unnamed_addr constant [9 x i8] c"compared\00"
@.tabled = private unnamed_addr constant [7 x i8] c"tabled\00"
@.plain = private unnamed_addr constant [6 x i8] c"plain\00"

; out = 3 s
define void @scaled(ptr nocapture readonly %s, ptr nocapture writeonly %out) #0 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  ret void
}

define internal ptr @scaled_aug(ptr %s, ptr %ds, ptr %out, ptr %dout) {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  %active = icmp ne ptr %ds, %s
  %kept = select i1 %active, ptr %ds, ptr null
  %tape = call ptr @malloc(i64 16)
  store ptr %kept, ptr %tape, align 8
  %second = getelementptr inbounds ptr, ptr %tape, i64 1
  store ptr %dout, ptr %second, align 8
  ret ptr %tape
}

; Only uses the addresses the augmented forward pass kept.
define internal void @scaled_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) {
entry:
  %kept = load ptr, ptr %tape, align 8
  %second = getelementptr inbounds ptr, ptr %tape, i64 1
  %kdout = load ptr, ptr %second, align 8
  call void @free(ptr %tape)
  %g = load double, ptr %kdout, align 8
  store double 0.000000e+00, ptr %kdout, align 8
  %active = icmp ne ptr %kept, null
  br i1 %active, label %add, label %exit

add:
  %d = load double, ptr %kept, align 8
  %g3 = fmul double %g, 3.000000e+00
  %d1 = fadd double %d, %g3
  store double %d1, ptr %kept, align 8
  br label %exit

exit:
  ret void
}

; out = 3 s, by a rule that forgets its shadows after the forward pass
define void @looked(ptr nocapture readonly %s, ptr nocapture writeonly %out) #0 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  ret void
}

define internal ptr @looked_aug(ptr %s, ptr %ds, ptr %out, ptr %dout) {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  %active = icmp ne ptr %ds, %s
  %bit = zext i1 %active to i64
  %tape = inttoptr i64 %bit to ptr
  ret ptr %tape
}

define internal void @looked_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) {
entry:
  %g = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %active = icmp ne ptr %tape, null
  br i1 %active, label %add, label %exit

add:
  %d = load double, ptr %ds, align 8
  %g3 = fmul double %g, 3.000000e+00
  %d1 = fadd double %d, %g3
  store double %d1, ptr %ds, align 8
  br label %exit

exit:
  ret void
}

%tape = type { double, double, double }

; out = 3 s, by a rule that only compares its shadows and returns a struct tape
define void @table(ptr nocapture readonly %s, ptr nocapture writeonly %out) #0 {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  ret void
}

define internal void @table_aug(ptr noalias sret(%tape) align 8 %t, ptr %s, ptr %ds, ptr %out, ptr %dout) {
entry:
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  %active = icmp ne ptr %ds, %s
  %flag = uitofp i1 %active to double
  store double %flag, ptr %t, align 8
  %t1 = getelementptr inbounds %tape, ptr %t, i64 0, i32 1
  store double 3.000000e+00, ptr %t1, align 8
  %t2 = getelementptr inbounds %tape, ptr %t, i64 0, i32 2
  store double %v, ptr %t2, align 8
  ret void
}

define internal void @table_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr byval(%tape) align 8 %t) {
entry:
  %g = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %flag = load double, ptr %t, align 8
  %t1 = getelementptr inbounds %tape, ptr %t, i64 0, i32 1
  %by = load double, ptr %t1, align 8
  %active = fcmp une double %flag, 0.000000e+00
  br i1 %active, label %add, label %exit

add:
  %d = load double, ptr %ds, align 8
  %g3 = fmul double %g, %by
  %d1 = fadd double %d, %g3
  store double %d1, ptr %ds, align 8
  br label %exit

exit:
  ret void
}

; 3 q[0] q[1]
define internal double @direct(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @scaled(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal double @compared(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @looked(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal double @tabled(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  call void @table(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal double @thrice(ptr nocapture readonly %p) #0 {
entry:
  %v = load double, ptr %p, align 8
  %m = fmul double %v, 3.000000e+00
  ret double %m
}

define internal double @passes(ptr nocapture readonly %p) #0 {
entry:
  %v = call double @thrice(ptr nocapture readonly %p)
  ret double %v
}

define internal double @plain(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %ab, ptr %s, align 8
  %v = call double @passes(ptr nocapture readonly %s)
  ret double %v
}

define internal void @callee(ptr nocapture readonly %s, ptr nocapture writeonly %r) #0 {
entry:
  %s1 = getelementptr inbounds double, ptr %s, i64 1
  call void @scaled(ptr nocapture readonly %s1, ptr nocapture writeonly %r)
  ret void
}

define internal double @through(ptr nocapture readonly %q) #0 {
entry:
  %s = alloca [2 x double], align 8
  %r = alloca double, align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %a = load double, ptr %q, align 8
  %b = load double, ptr %q1, align 8
  %ab = fmul double %a, %b
  store double %a, ptr %s, align 8
  %s1 = getelementptr inbounds double, ptr %s, i64 1
  store double %ab, ptr %s1, align 8
  call void @callee(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

; The function Enzyme differentiates itself, with heap slots of one iteration.
define internal double @looped(ptr nocapture readonly %q) #0 {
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
  store double %ab, ptr %s, align 8
  call void @scaled(ptr nocapture readonly %s, ptr nocapture writeonly %r)
  %v = load double, ptr %r, align 8
  %v2 = fmul double %v, %v
  %sum1 = fadd double %sum, %v2
  call void @free(ptr %s)
  call void @free(ptr %r)
  %i1 = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i1, 3
  br i1 %c, label %exit, label %loop

exit:
  ret double %sum1
}

define double @fdirect(ptr %q) {
entry:
  %v = call double @direct(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fcompared(ptr %q) {
entry:
  %v = call double @compared(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @ftabled(ptr %q) {
entry:
  %v = call double @tabled(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fplain(ptr %q) {
entry:
  %v = call double @plain(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define double @fthrough(ptr %q) {
entry:
  %v = call double @through(ptr %q)
  %m = fmul double %v, %v
  ret double %m
}

define i32 @main() {
entry:
  %q = alloca [2 x double], align 8
  %dq = alloca [2 x double], align 8
  %q1 = getelementptr inbounds double, ptr %q, i64 1
  %dq1 = getelementptr inbounds double, ptr %dq, i64 1
  store double 2.000000e+00, ptr %q, align 8
  store double 5.000000e+00, ptr %q1, align 8

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %0 = call double (...) @__enzyme_autodiff(ptr @fdirect, ptr %q, ptr %dq)
  %d0 = load double, ptr %dq, align 8
  %d1 = load double, ptr %dq1, align 8
  %p0 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.direct, double %d0, double %d1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %1 = call double (...) @__enzyme_autodiff(ptr @fthrough, ptr %q, ptr %dq)
  %t0 = load double, ptr %dq, align 8
  %t1 = load double, ptr %dq1, align 8
  %p1 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.through, double %t0, double %t1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %2 = call double (...) @__enzyme_autodiff(ptr @looped, ptr %q, ptr %dq)
  %l0 = load double, ptr %dq, align 8
  %l1 = load double, ptr %dq1, align 8
  %p2 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.looped, double %l0, double %l1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %3 = call double (...) @__enzyme_autodiff(ptr @fcompared, ptr %q, ptr %dq)
  %c0 = load double, ptr %dq, align 8
  %c1 = load double, ptr %dq1, align 8
  %p3 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.compared, double %c0, double %c1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %4 = call double (...) @__enzyme_autodiff(ptr @ftabled, ptr %q, ptr %dq)
  %b0 = load double, ptr %dq, align 8
  %b1 = load double, ptr %dq1, align 8
  %p4 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.tabled, double %b0, double %b1)

  call void @llvm.memset.p0.i64(ptr align 8 %dq, i8 0, i64 16, i1 false)
  %5 = call double (...) @__enzyme_autodiff(ptr @fplain, ptr %q, ptr %dq)
  %n0 = load double, ptr %dq, align 8
  %n1 = load double, ptr %dq1, align 8
  %p5 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @.plain, double %n0, double %n1)
  ret i32 0
}

declare double @__enzyme_autodiff(...)
declare ptr @malloc(i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

attributes #0 = { noinline }

; f = (3 q0 q1)^2 at (2, 5), and three times that in @looped.
; EXEC: direct 900.000000 360.000000
; EXEC-NEXT: through 900.000000 360.000000
; EXEC-NEXT: looped 2700.000000 1080.000000
; EXEC-NEXT: compared 900.000000 360.000000
; EXEC-NEXT: tabled 900.000000 360.000000
; EXEC-NEXT: plain 900.000000 360.000000

; CHECK: define internal {{.*}}@augmented_direct(
; CHECK: [[DS:%"[^"]+'mi"]] = {{.*}}call {{.*}}@malloc(i64 8)
; CHECK: [[DR:%"[^"]+'mi"]] = {{.*}}call {{.*}}@malloc(i64 8)
; CHECK: call ptr @scaled_aug(ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[DS]], ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[DR]])

; CHECK: define internal {{.*}}@augmented_through(
; CHECK: call {{.*}}@augmented_callee(ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*%"[^"]+'mi"}}, ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*%"[^"]+'mi"}})

; CHECK: define internal void @diffelooped(
; CHECK: call ptr @scaled_aug(ptr {{[^,]*}}%s, ptr {{[^,]*}}%"s'mi", ptr {{[^,]*}}%r, ptr {{[^,]*}}%"r'mi")

; CHECK: define internal {{.*}}@augmented_compared(
; CHECK: [[CS:%"[^"]+'mi"]] = alloca double
; CHECK: [[CR:%"[^"]+'mi"]] = alloca double
; CHECK: call ptr @looked_aug(ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[CS]], ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[CR]])

; CHECK: define internal {{.*}}@augmented_tabled(
; CHECK: [[TS:%"[^"]+'mi"]] = alloca double
; CHECK: [[TR:%"[^"]+'mi"]] = alloca double
; CHECK: call {{.*}}@fixaugment_table_aug(ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[TS]], ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[TR]])

; CHECK: define internal {{.*}}@augmented_plain(
; CHECK-NOT: 'mi"
; CHECK: ret
