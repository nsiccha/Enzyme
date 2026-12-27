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

; CHECK: define double @same_block(
; CHECK: %seen = load volatile double, ptr %slot, align 8
; CHECK-NEXT:   ret double %seen
