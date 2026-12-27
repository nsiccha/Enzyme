; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -opaque-pointers -simple-gvn -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -opaque-pointers -passes="simple-gvn" -S | FileCheck %s

; `try { s += x; own(k); } catch { return s; }` as Julia compiles it: the handler reads
; the variable with a volatile load. The store of the try block does not reach the
; handler in the CFG, but it ran before `own` threw.

declare i32 @setjmp(ptr) returns_twice
declare void @own(i64)

define double @handler(double %x, double %init, i64 %k, ptr %buf) {
entry:
  %slot = alloca double, align 8
  store volatile double %init, ptr %slot, align 8
  %r = call i32 @setjmp(ptr %buf)
  %normal = icmp eq i32 %r, 0
  br i1 %normal, label %try, label %catch

try:
  %sum = fadd double %init, %x
  store volatile double %sum, ptr %slot, align 8
  call void @own(i64 %k)
  ret double %sum

catch:
  %seen = load volatile double, ptr %slot, align 8
  ret double %seen
}

; CHECK: define double @handler(
; CHECK: catch:
; CHECK-NEXT:   %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   ret double %seen

define double @same_block(double %x) {
entry:
  %slot = alloca double, align 8
  store volatile double %x, ptr %slot, align 8
  %seen = load volatile double, ptr %slot, align 8
  ret double %seen
}

; The read stays, but nothing else can have written the variable.
; CHECK: define double @same_block(
; CHECK: %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   ret double %x

; `try { own(k); } catch { return x; }`: the variable never changes after the handler
; is set up.
define double @unchanged(double %x, i64 %k, ptr %buf) {
entry:
  %slot = alloca double, align 8
  store volatile double %x, ptr %slot, align 8
  %r = call i32 @setjmp(ptr %buf)
  %normal = icmp eq i32 %r, 0
  br i1 %normal, label %try, label %catch

try:
  call void @own(i64 %k)
  ret double %x

catch:
  %seen = load volatile double, ptr %slot, align 8
  ret double %seen
}

; CHECK: define double @unchanged(
; CHECK: catch:
; CHECK-NEXT:   %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   ret double %x

; The second call of @own can throw to the handler that the previous iteration set up. The
; variable is then newer than the value that iteration knew.
define double @next_iteration(ptr %xs, i64 %n, ptr %buf) {
entry:
  %slot = alloca double, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %try ]
  %xp = getelementptr inbounds double, ptr %xs, i64 %i
  %x = load double, ptr %xp, align 8
  store volatile double %x, ptr %slot, align 8
  call void @own(i64 %i)
  %r = call i32 @setjmp(ptr %buf)
  %normal = icmp eq i32 %r, 0
  br i1 %normal, label %try, label %catch

try:
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

catch:
  %seen = load volatile double, ptr %slot, align 8
  ret double %seen

exit:
  ret double 0.000000e+00
}

; CHECK: define double @next_iteration(
; CHECK: catch:
; CHECK-NEXT:   %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   ret double %seen

declare { i32, ptr } @julia.except_enter(ptr) returns_twice
declare void @ijl_pop_handler(ptr, i32)

; A `try` in a loop, as Julia 1.12 compiles it. Each iteration removes its handler.
define double @julia_loop(ptr %xs, i64 %n, ptr %task) {
entry:
  %slot = alloca double, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %try ]
  %xp = getelementptr inbounds double, ptr %xs, i64 %i
  %x = load double, ptr %xp, align 8
  store volatile double %x, ptr %slot, align 8
  %e = call { i32, ptr } @julia.except_enter(ptr %task)
  %r = extractvalue { i32, ptr } %e, 0
  %normal = icmp eq i32 %r, 0
  br i1 %normal, label %try, label %catch

try:
  call void @own(i64 %i)
  call void @ijl_pop_handler(ptr %task, i32 1)
  %next = add i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

catch:
  %seen = load volatile double, ptr %slot, align 8
  call void @ijl_pop_handler(ptr %task, i32 1)
  ret double %seen

exit:
  ret double 0.000000e+00
}

; CHECK: define double @julia_loop(
; CHECK: catch:
; CHECK-NEXT:   %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   call void @ijl_pop_handler(ptr %task, i32 1)
; CHECK-NEXT:   ret double %x
