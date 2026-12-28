; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -opaque-pointers -simple-gvn -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -opaque-pointers -passes="simple-gvn" -S | FileCheck %s

; A loop reads a variable and changes it later in the same block. From the
; second round on, the load sees that change, not the store before the loop.

declare void @change(ptr nocapture)
declare void @look(ptr nocapture readonly)

define double @store_behind_load(double %x, i64 %n) {
entry:
  %var = alloca double, align 8
  store double %x, ptr %var, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %val = load double, ptr %var, align 8
  %new = fmul double %val, %x
  store double %new, ptr %var, align 8
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %val
}

; CHECK-LABEL: define double @store_behind_load(
; CHECK: loop:
; CHECK: %val = load double, ptr %var, align 8
; CHECK-NEXT: %new = fmul double %val, %x
; CHECK: ret double %val

define double @call_behind_load(double %x, i64 %n) {
entry:
  %var = alloca double, align 8
  store double %x, ptr %var, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  %val = load double, ptr %var, align 8
  %sum.next = fadd double %sum, %val
  call void @change(ptr nocapture %var)
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

; CHECK-LABEL: define double @call_behind_load(
; CHECK: loop:
; CHECK: %val = load double, ptr %var, align 8
; CHECK-NEXT: %sum.next = fadd double %sum, %val

; The change is in another block of the loop.
define double @store_in_latch(double %x, i64 %n) {
entry:
  %var = alloca double, align 8
  store double %x, ptr %var, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %latch ]
  %val = load double, ptr %var, align 8
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %latch

latch:
  %new = fmul double %val, %x
  store double %new, ptr %var, align 8
  br label %loop

exit:
  ret double %val
}

; CHECK-LABEL: define double @store_in_latch(
; CHECK: %val = load double, ptr %var, align 8
; CHECK: ret double %val

; Nothing in the loop changes the variable: the value is still known.
define double @unchanged_in_loop(double %x, double %y, i64 %n) {
entry:
  %var = alloca double, align 8
  store double %y, ptr %var, align 8
  store double %x, ptr %var, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  %val = load double, ptr %var, align 8
  %sum.next = fadd double %sum, %val
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

; CHECK-LABEL: define double @unchanged_in_loop(
; CHECK: loop:
; CHECK-NOT: load double
; CHECK: %sum.next = fadd double %sum, %x
; CHECK: ret double %sum.next

; The call behind the load only reads the variable.
define double @read_behind_load(double %x, double %y, i64 %n) {
entry:
  %var = alloca double, align 8
  store double %y, ptr %var, align 8
  store double %x, ptr %var, align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %loop ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %loop ]
  %val = load double, ptr %var, align 8
  %sum.next = fadd double %sum, %val
  call void @look(ptr nocapture readonly %var)
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %sum.next
}

; CHECK-LABEL: define double @read_behind_load(
; CHECK: loop:
; CHECK-NOT: load double
; CHECK: %sum.next = fadd double %sum, %x
; CHECK: ret double %sum.next

; Every round sets the variable before it reads it.
define double @set_in_each_round(double %x, i64 %n) {
entry:
  %var = alloca double, align 8
  br label %head

head:
  %i = phi i64 [ 0, %entry ], [ %i.next, %body ]
  %sum = phi double [ 0.0, %entry ], [ %sum.next, %body ]
  %f = sitofp i64 %i to double
  %v = fmul double %f, %x
  store double %v, ptr %var, align 8
  br label %body

body:
  %val = load double, ptr %var, align 8
  %sum.next = fadd double %sum, %val
  store double 0.0, ptr %var, align 8
  %i.next = add i64 %i, 1
  %done = icmp eq i64 %i.next, %n
  br i1 %done, label %exit, label %head

exit:
  ret double %sum.next
}

; CHECK-LABEL: define double @set_in_each_round(
; CHECK: body:
; CHECK-NOT: load double
; CHECK: %sum.next = fadd double %sum, %v
; CHECK: ret double %sum.next
