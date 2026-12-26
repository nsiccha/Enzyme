; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme,preserve-nvvm-end,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; That a function neither captures a pointer nor accesses memory through it does
; not hold for the shadow if a custom rule is called with it. The augmented
; forward pass of @scaled keeps both shadow addresses in its tape, and its
; reverse pass uses those. The rule of @ignoring adds to the shadow of an
; argument that @ignoring only compares with null. Were the shadow arguments of
; the functions in between nocapture or readnone, LLVM would delete the stores of
; the seed before the reverse pass, or the load of the result after it.
;
; An argument that no derivative captures stays nocapture: those of @plain, which
; calls no rule, and those of @looking, whose rule captures nothing.
; %y of @looking is not writeonly, as its rule may read %y in the reverse pass.

@__enzyme_register_gradient_scaled = global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_rev]
@__enzyme_register_gradient_ignoring = global [3 x ptr] [ptr @ignoring, ptr @ignoring_aug, ptr @ignoring_rev]
@__enzyme_register_gradient_looked = global [3 x ptr] [ptr @looked, ptr @looked_aug, ptr @looked_rev]

@fmt = private unnamed_addr constant [7 x i8] c"%s %f\0A\00"
@n1 = private unnamed_addr constant [7 x i8] c"direct\00"
@n2 = private unnamed_addr constant [7 x i8] c"nested\00"
@n3 = private unnamed_addr constant [10 x i8] c"recursive\00"
@n4 = private unnamed_addr constant [8 x i8] c"ignored\00"
@n5 = private unnamed_addr constant [8 x i8] c"looking\00"
@n6 = private unnamed_addr constant [6 x i8] c"plain\00"

declare void @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)
declare noalias ptr @malloc(i64)
declare void @free(ptr nocapture)

; y = 3 x
define internal void @scaled(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 3.0
  store double %r, ptr %y, align 8
  ret void
}

define internal ptr @scaled_aug(ptr %x, ptr %dx, ptr %y, ptr %dy) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 3.0
  store double %r, ptr %y, align 8
  %tape = call ptr @malloc(i64 16)
  store ptr %dx, ptr %tape, align 8
  %second = getelementptr inbounds ptr, ptr %tape, i64 1
  store ptr %dy, ptr %second, align 8
  ret ptr %tape
}

define internal void @scaled_rev(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %tape) noinline nounwind {
  %keptx = load ptr, ptr %tape, align 8
  %second = getelementptr inbounds ptr, ptr %tape, i64 1
  %kepty = load ptr, ptr %second, align 8
  call void @free(ptr %tape)
  %seed = load double, ptr %kepty, align 8
  store double 0.0, ptr %kepty, align 8
  %old = load double, ptr %keptx, align 8
  %add = fmul double %seed, 3.0
  %new = fadd double %old, %add
  store double %new, ptr %keptx, align 8
  ret void
}

; y = 3 x if there is an aux; the rule also adds dy to the shadow of aux
define internal void @ignoring(ptr nocapture readonly %x, ptr nocapture writeonly %y, ptr nocapture readnone %aux) noinline nounwind {
  %v = load double, ptr %x, align 8
  %some = icmp ne ptr %aux, null
  %c = select i1 %some, double 3.0, double 0.0
  %r = fmul double %v, %c
  store double %r, ptr %y, align 8
  ret void
}

define internal void @ignoring_aug(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %aux, ptr %daux) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 3.0
  store double %r, ptr %y, align 8
  ret void
}

define internal void @ignoring_rev(ptr %x, ptr %dx, ptr %y, ptr %dy, ptr %aux, ptr %daux) noinline nounwind {
  %seed = load double, ptr %dy, align 8
  store double 0.0, ptr %dy, align 8
  %old = load double, ptr %dx, align 8
  %add = fmul double %seed, 3.0
  %new = fadd double %old, %add
  store double %new, ptr %dx, align 8
  %oldaux = load double, ptr %daux, align 8
  %newaux = fadd double %oldaux, %seed
  store double %newaux, ptr %daux, align 8
  ret void
}

; y = 3 x, with a rule that captures nothing
define internal void @looked(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 3.0
  store double %r, ptr %y, align 8
  ret void
}

define internal void @looked_aug(ptr nocapture readonly %x, ptr nocapture %dx, ptr nocapture writeonly %y, ptr nocapture %dy) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 3.0
  store double %r, ptr %y, align 8
  ret void
}

define internal void @looked_rev(ptr nocapture %x, ptr nocapture %dx, ptr nocapture %y, ptr nocapture %dy) noinline nounwind {
  %seed = load double, ptr %dy, align 8
  store double 0.0, ptr %dy, align 8
  %old = load double, ptr %dx, align 8
  %add = fmul double %seed, 3.0
  %new = fadd double %old, %add
  store double %new, ptr %dx, align 8
  ret void
}

define internal void @direct(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  call void @scaled(ptr %x, ptr %y)
  ret void
}

define internal void @nested(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  call void @direct(ptr %x, ptr %y)
  ret void
}

define internal void @recursive(ptr nocapture readonly %x, ptr nocapture writeonly %y, i64 %n) noinline nounwind {
  %done = icmp eq i64 %n, 0
  br i1 %done, label %last, label %again

again:
  %m = add i64 %n, -1
  call void @recursive(ptr %x, ptr %y, i64 %m)
  ret void

last:
  call void @scaled(ptr %x, ptr %y)
  ret void
}

define internal void @ignored(ptr nocapture readonly %x, ptr nocapture writeonly %y, ptr nocapture readnone %aux) noinline nounwind {
  call void @ignoring(ptr %x, ptr %y, ptr %aux)
  ret void
}

define internal void @looking(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  call void @looked(ptr %x, ptr %y)
  ret void
}

define internal void @plain(ptr nocapture readonly %x, ptr nocapture writeonly %y) noinline nounwind {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %y, align 8
  ret void
}

; Each caller squares what the callee wrote to a local variable, whose shadow the
; reverse pass seeds before it differentiates the callee.
define internal void @call_direct(ptr nocapture readonly %x, ptr nocapture writeonly %out) nounwind {
  %y = alloca double, align 8
  call void @direct(ptr %x, ptr %y)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define internal void @call_nested(ptr nocapture readonly %x, ptr nocapture writeonly %out) nounwind {
  %y = alloca double, align 8
  call void @nested(ptr %x, ptr %y)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define internal void @call_recursive(ptr nocapture readonly %x, ptr nocapture writeonly %out) nounwind {
  %y = alloca double, align 8
  call void @recursive(ptr %x, ptr %y, i64 3)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define internal void @call_ignored(ptr nocapture readonly %x, ptr nocapture writeonly %out, ptr nocapture readnone %aux) nounwind {
  %y = alloca double, align 8
  call void @ignored(ptr %x, ptr %y, ptr %aux)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define internal void @call_looking(ptr nocapture readonly %x, ptr nocapture writeonly %out) nounwind {
  %y = alloca double, align 8
  call void @looking(ptr %x, ptr %y)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define internal void @call_plain(ptr nocapture readonly %x, ptr nocapture writeonly %out) nounwind {
  %y = alloca double, align 8
  call void @plain(ptr %x, ptr %y)
  %v = load double, ptr %y, align 8
  %sq = fmul double %v, %v
  store double %sq, ptr %out, align 8
  ret void
}

define i32 @main(i32 %argc, ptr %argv) {
  %one = sitofp i32 %argc to double
  %at = fadd double %one, 1.0
  %x = alloca double, align 8
  %dx = alloca [6 x double], align 8
  %y = alloca double, align 8
  %dy = alloca [6 x double], align 8
  %aux = alloca double, align 8
  %daux = alloca double, align 8
  store double %at, ptr %x, align 8
  store double 0.0, ptr %y, align 8
  store double 0.0, ptr %aux, align 8
  store double 0.0, ptr %daux, align 8
  store [6 x double] zeroinitializer, ptr %dx, align 8
  store [6 x double] [double 1.0, double 1.0, double 1.0, double 1.0, double 1.0, double 1.0], ptr %dy, align 8
  %dx1 = getelementptr inbounds double, ptr %dx, i64 1
  %dx2 = getelementptr inbounds double, ptr %dx, i64 2
  %dx3 = getelementptr inbounds double, ptr %dx, i64 3
  %dx4 = getelementptr inbounds double, ptr %dx, i64 4
  %dx5 = getelementptr inbounds double, ptr %dx, i64 5
  %dy1 = getelementptr inbounds double, ptr %dy, i64 1
  %dy2 = getelementptr inbounds double, ptr %dy, i64 2
  %dy3 = getelementptr inbounds double, ptr %dy, i64 3
  %dy4 = getelementptr inbounds double, ptr %dy, i64 4
  %dy5 = getelementptr inbounds double, ptr %dy, i64 5
  call void (...) @__enzyme_autodiff(ptr @call_direct, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  call void (...) @__enzyme_autodiff(ptr @call_nested, metadata !"enzyme_dup", ptr %x, ptr %dx1, metadata !"enzyme_dup", ptr %y, ptr %dy1)
  call void (...) @__enzyme_autodiff(ptr @call_recursive, metadata !"enzyme_dup", ptr %x, ptr %dx2, metadata !"enzyme_dup", ptr %y, ptr %dy2)
  call void (...) @__enzyme_autodiff(ptr @call_ignored, metadata !"enzyme_dup", ptr %x, ptr %dx3, metadata !"enzyme_dup", ptr %y, ptr %dy3, metadata !"enzyme_dup", ptr %aux, ptr %daux)
  call void (...) @__enzyme_autodiff(ptr @call_looking, metadata !"enzyme_dup", ptr %x, ptr %dx4, metadata !"enzyme_dup", ptr %y, ptr %dy4)
  call void (...) @__enzyme_autodiff(ptr @call_plain, metadata !"enzyme_dup", ptr %x, ptr %dx5, metadata !"enzyme_dup", ptr %y, ptr %dy5)
  %r0 = load double, ptr %dx, align 8
  %r1 = load double, ptr %dx1, align 8
  %r2 = load double, ptr %dx2, align 8
  %r3 = load double, ptr %dx3, align 8
  %r3a = load double, ptr %daux, align 8
  %r4 = load double, ptr %dx4, align 8
  %r5 = load double, ptr %dx5, align 8
  %p0 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n1, double %r0)
  %p1 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n2, double %r1)
  %p2 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n3, double %r2)
  %p3 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n4, double %r3)
  %p3a = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n4, double %r3a)
  %p4 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n5, double %r4)
  %p5 = call i32 (ptr, ...) @printf(ptr @fmt, ptr @n6, double %r5)
  ret i32 0
}

; EXEC: direct 36.000000
; EXEC-NEXT: nested 36.000000
; EXEC-NEXT: recursive 36.000000
; EXEC-NEXT: ignored 36.000000
; EXEC-NEXT: ignored 12.000000
; EXEC-NEXT: looking 36.000000
; EXEC-NEXT: plain 32.000000

; CHECK: define internal {{.*}}@augmented_direct(ptr {{[^%]*}}%x, ptr %"x'", ptr {{[^%]*}}%y, ptr %"y'")
; CHECK: define internal {{.*}}@augmented_nested(ptr {{[^%]*}}%x, ptr %"x'", ptr {{[^%]*}}%y, ptr %"y'")
; CHECK: define internal {{.*}}@augmented_recursive(ptr {{[^%]*}}%x, ptr %"x'", ptr {{[^%]*}}%y, ptr %"y'", i64 %n)
; CHECK: define internal {{.*}}@diffecall_ignored{{.*}}(ptr {{.*}}, ptr nocapture %"aux'")
; CHECK: define internal {{.*}}@augmented_ignored(ptr {{.*}}, ptr nocapture readnone %"aux'")
; CHECK: define internal {{.*}}@diffeignored(ptr {{.*}}, ptr nocapture %"aux'")
; CHECK: define internal {{.*}}@augmented_looking(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture %y, ptr nocapture %"y'")
; CHECK: define internal {{.*}}@diffelooking(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture %y, ptr nocapture %"y'")
; CHECK: define internal {{.*}}@augmented_plain(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture writeonly %y, ptr nocapture %"y'")
; CHECK: define internal {{.*}}@diffeplain(ptr nocapture readonly %x, ptr nocapture %"x'", ptr nocapture writeonly %y, ptr nocapture %"y'", double %v)
