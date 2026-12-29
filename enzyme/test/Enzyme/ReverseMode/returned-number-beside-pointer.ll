; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s | FileCheck %s; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s | FileCheck %s --check-prefix=COPIES; fi

; A function returns a number and a pointer, and its caller uses both. The
; derivative of the function can return the shadow of the pointer, or take the
; adjoint of the number, but not both for one result. The number is handed back
; in memory instead. An augmented forward pass is such a function: it returns
; its tape beside the number (@kept). The program returns how many of the
; gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)
declare { ptr, double } @__enzyme_augmentfwd(...)
declare void @__enzyme_reverse(...)

@x = internal global [4 x double] [double 3.0, double 5.0, double 2.0, double 1.0]
@dx = internal global [4 x double] zeroinitializer

define internal { double, ptr } @step(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  ret { double, ptr } %b
}

; x[0]^2 * x[1]
define double @direct(ptr %x) {
entry:
  %h = call { double, ptr } @step(ptr %x)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

; The attributes say that the function only reads memory.
define internal { double, ptr } @reads(ptr readonly %x) noinline nounwind willreturn memory(argmem: read) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  ret { double, ptr } %b
}

define double @readonly(ptr %x) {
entry:
  %h = call { double, ptr } @reads(ptr %x) memory(argmem: read)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

define internal { double, ptr } @again(ptr %x) noinline {
entry:
  %h = call { double, ptr } @step(ptr %x)
  ret { double, ptr } %h
}

define double @onward(ptr %x) {
entry:
  %h = call { double, ptr } @again(ptr %x)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

; The result is stored as a whole.
define double @stored(ptr %x) {
entry:
  %s = alloca { double, ptr }, align 8
  %h = call { double, ptr } @step(ptr %x)
  store { double, ptr } %h, ptr %s, align 8
  %n = load double, ptr %s, align 8
  %sp = getelementptr { double, ptr }, ptr %s, i64 0, i32 1
  %p = load ptr, ptr %sp, align 8
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

; The pointers are kept for a second loop, as a tape is. The attribute says that
; the second argument was removed, as in a derivative that Enzyme.jl has made.
define internal { { ptr, ptr }, double } @taping(ptr %x) noinline "enzyme_parmremove"="1" {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { { ptr, ptr }, double } undef, ptr %q, 0, 0
  %b = insertvalue { { ptr, ptr }, double } %a, ptr %x, 0, 1
  %c = insertvalue { { ptr, ptr }, double } %b, double %m, 1
  ret { { ptr, ptr }, double } %c
}

; The sum of x[i]^2 * x[i+1] for i < 3
define double @kept(ptr %x) {
entry:
  %tapes = alloca [3 x { ptr, ptr }], align 8
  %buf = alloca [3 x double], align 8
  br label %first

first:
  %i = phi i64 [ 0, %entry ], [ %i.next, %first ]
  %xi = getelementptr double, ptr %x, i64 %i
  %h = call { { ptr, ptr }, double } @taping(ptr %xi)
  %t = extractvalue { { ptr, ptr }, double } %h, 0
  %n = extractvalue { { ptr, ptr }, double } %h, 1
  %b = getelementptr [3 x double], ptr %buf, i64 0, i64 %i
  store double %n, ptr %b, align 8
  %ti = getelementptr [3 x { ptr, ptr }], ptr %tapes, i64 0, i64 %i
  %t0 = extractvalue { ptr, ptr } %t, 0
  store ptr %t0, ptr %ti, align 8
  %i.next = add nuw nsw i64 %i, 1
  %more = icmp ne i64 %i.next, 3
  br i1 %more, label %first, label %second

second:
  %j = phi i64 [ 0, %first ], [ %j.next, %second ]
  %s = phi double [ 0.0, %first ], [ %s.next, %second ]
  %bj = getelementptr [3 x double], ptr %buf, i64 0, i64 %j
  %nj = load double, ptr %bj, align 8
  %tj = getelementptr [3 x { ptr, ptr }], ptr %tapes, i64 0, i64 %j
  %p = load ptr, ptr %tj, align 8
  %e = load double, ptr %p, align 8
  %m = fmul double %nj, %e
  %s.next = fadd double %s, %m
  %j.next = add nuw nsw i64 %j, 1
  %again = icmp ne i64 %j.next, 3
  br i1 %again, label %second, label %exit

exit:
  ret double %s.next
}

; x[0] * x[1] * x[2], and a pointer to x[3]
define internal { double, ptr } @product(ptr %x, i64 %n) noinline {
entry:
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

last:
  %l = insertvalue { double, ptr } { double 1.0, ptr undef }, ptr %x, 1
  ret { double, ptr } %l

more:
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %n1 = sub i64 %n, 1
  %h = call { double, ptr } @product(ptr %q, i64 %n1)
  %d = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %m = fmul double %v, %d
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %p, 1
  ret { double, ptr } %b
}

; x[0] * x[1] * x[2] * x[3]
define double @recursive(ptr %x) {
entry:
  %h = call { double, ptr } @product(ptr %x, i64 3)
  %n = extractvalue { double, ptr } %h, 0
  %p = extractvalue { double, ptr } %h, 1
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

define internal { <2 x double>, ptr } @pair(ptr %x) noinline {
entry:
  %v = load <2 x double>, ptr %x, align 8
  %m = fmul <2 x double> %v, %v
  %q = getelementptr double, ptr %x, i64 2
  %a = insertvalue { <2 x double>, ptr } undef, <2 x double> %m, 0
  %b = insertvalue { <2 x double>, ptr } %a, ptr %q, 1
  ret { <2 x double>, ptr } %b
}

; (x[0]^2 + x[1]^2) * x[2]
define double @vector(ptr %x) {
entry:
  %h = call { <2 x double>, ptr } @pair(ptr %x)
  %n = extractvalue { <2 x double>, ptr } %h, 0
  %p = extractvalue { <2 x double>, ptr } %h, 1
  %n0 = extractelement <2 x double> %n, i64 0
  %n1 = extractelement <2 x double> %n, i64 1
  %s = fadd double %n0, %n1
  %e = load double, ptr %p, align 8
  %r = fmul double %s, %e
  ret double %r
}

; A struct of a pointer, a float and an int is returned as a pointer and an i64.
define internal { ptr, i64 } @pack(ptr %x, i32 %k) noinline {
entry:
  %v = load double, ptr %x, align 8
  %t = fptrunc double %v to float
  %m = fmul float %t, %t
  %q = getelementptr double, ptr %x, i64 1
  %f = bitcast float %m to i32
  %lo = zext i32 %f to i64
  %k64 = zext i32 %k to i64
  %hi = shl i64 %k64, 32
  %o = or i64 %hi, %lo
  %a = insertvalue { ptr, i64 } undef, ptr %q, 0
  %b = insertvalue { ptr, i64 } %a, i64 %o, 1
  ret { ptr, i64 } %b
}

define double @packed(ptr %x) {
entry:
  %h = call { ptr, i64 } @pack(ptr %x, i32 7)
  %p = extractvalue { ptr, i64 } %h, 0
  %o = extractvalue { ptr, i64 } %h, 1
  %lo = trunc i64 %o to i32
  %f = bitcast i32 %lo to float
  %n = fpext float %f to double
  %e = load double, ptr %p, align 8
  %r = fmul double %n, %e
  ret double %r
}

define internal i32 @wrong(double %a, double %b, double %c, double %d) {
entry:
  %g = load <4 x double>, ptr @dx, align 8
  %e0 = insertelement <4 x double> undef, double %a, i64 0
  %e1 = insertelement <4 x double> %e0, double %b, i64 1
  %e2 = insertelement <4 x double> %e1, double %c, i64 2
  %e3 = insertelement <4 x double> %e2, double %d, i64 3
  %ne = fcmp une <4 x double> %g, %e3
  %bits = bitcast <4 x i1> %ne to i4
  %any = icmp ne i4 %bits, 0
  %r = zext i1 %any to i32
  store [4 x double] zeroinitializer, ptr @dx, align 8
  ret i32 %r
}

define i32 @main() {
entry:
  call double (...) @__enzyme_autodiff(ptr @direct, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %direct = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  call double (...) @__enzyme_autodiff(ptr @readonly, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %readonly = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  call double (...) @__enzyme_autodiff(ptr @onward, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %onward = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  call double (...) @__enzyme_autodiff(ptr @stored, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %stored = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  call double (...) @__enzyme_autodiff(ptr @kept, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %kept = call i32 @wrong(double 30.0, double 29.0, double 29.0, double 4.0)
  call double (...) @__enzyme_autodiff(ptr @recursive, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %recursive = call i32 @wrong(double 10.0, double 6.0, double 15.0, double 30.0)
  call double (...) @__enzyme_autodiff(ptr @vector, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %vector = call i32 @wrong(double 12.0, double 20.0, double 34.0, double 0.0)
  call double (...) @__enzyme_autodiff(ptr @packed, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %packed = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  %direct.tapes = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @direct, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %direct.tape = extractvalue { ptr, double } %direct.tapes, 0
  call void (...) @__enzyme_reverse(ptr @direct, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr @x, ptr @dx, double 1.0, ptr %direct.tape)
  %direct.split = call i32 @wrong(double 30.0, double 9.0, double 0.0, double 0.0)
  %kept.tapes = call { ptr, double } (...) @__enzyme_augmentfwd(ptr @kept, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %kept.tape = extractvalue { ptr, double } %kept.tapes, 0
  call void (...) @__enzyme_reverse(ptr @kept, metadata !"enzyme_allocated", i64 -1, metadata !"enzyme_dup", ptr @x, ptr @dx, double 1.0, ptr %kept.tape)
  %kept.split = call i32 @wrong(double 30.0, double 29.0, double 29.0, double 4.0)
  %sum0 = add i32 %direct, %readonly
  %sum1 = add i32 %sum0, %onward
  %sum2 = add i32 %sum1, %stored
  %sum3 = add i32 %sum2, %kept
  %sum4 = add i32 %sum3, %recursive
  %sum5 = add i32 %sum4, %vector
  %sum6 = add i32 %sum5, %packed
  %sum7 = add i32 %sum6, %direct.split
  %sum8 = add i32 %sum7, %kept.split
  ret i32 %sum8
}

; CHECK: define internal void @diffedirect(ptr %x, ptr %"x'", double %differeturn)
; CHECK: %[[TAPE:.+]] = call { {{.*}}ptr{{.*}} } @augmented_preprocess_numbers_.0_step(ptr %x, ptr %"x'", ptr {{.*}}%numbers, ptr {{.*}}%"numbers'ipa")
; CHECK: call void @diffepreprocess_numbers_.0_step(ptr %x, ptr %"x'", ptr {{.*}}undef, ptr {{.*}}%"numbers'ipa"

; The recursion counts from a constant. It does not get a derivative per depth.
; COPIES-COUNT-2: define internal {{.*}} @augmented_preprocess_numbers_.0_product
; COPIES-NOT: define internal {{.*}} @augmented_preprocess_numbers_.0_product
