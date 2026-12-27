; RUN: if [ %llvmver -ge 16 ]; then %opt %s %OPnewLoadEnzyme -passes="enzyme,verify" -enzyme-preopt=false -S -o %t.ll && %lli %t.ll; fi

; Reverse mode in three directions of a loop that loads structs with numbers beside an
; integer. After the reverse of a load, the derivative of the loaded struct has to be zero
; again in every direction. It was cleared in the first direction only, so that in the
; others each element also got the derivatives of the elements behind it.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

declare void @__enzyme_autodiff(...)
declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)

; Each function returns the sum over i of (i + 1) * (the numbers of a[i]).
define double @first(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Integer}" %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s1, %loop ]
  %p = getelementptr inbounds { double, i64 }, ptr %a, i64 %i
  %v = load { double, i64 }, ptr %p, align 8
  %next = add nuw nsw i64 %i, 1
  %w = uitofp i64 %next to double
  %e0 = extractvalue { double, i64 } %v, 0
  %m0 = fmul double %e0, %w
  %s1 = fadd double %s, %m0
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s1
}

define double @last(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer, [-1,8]:Float@double}" %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s1, %loop ]
  %p = getelementptr inbounds { i64, double }, ptr %a, i64 %i
  %v = load { i64, double }, ptr %p, align 8
  %next = add nuw nsw i64 %i, 1
  %w = uitofp i64 %next to double
  %e0 = extractvalue { i64, double } %v, 1
  %m0 = fmul double %e0, %w
  %s1 = fadd double %s, %m0
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s1
}

define double @around(ptr nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Integer, [-1,8]:Float@double}" %a, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %s = phi double [ 0.000000e+00, %entry ], [ %s2, %loop ]
  %p = getelementptr inbounds { float, i32, double }, ptr %a, i64 %i
  %v = load { float, i32, double }, ptr %p, align 8
  %next = add nuw nsw i64 %i, 1
  %w = uitofp i64 %next to double
  %e0 = extractvalue { float, i32, double } %v, 0
  %x0 = fpext float %e0 to double
  %m0 = fmul double %x0, %w
  %s1 = fadd double %s, %m0
  %e1 = extractvalue { float, i32, double } %v, 2
  %m1 = fmul double %e1, %w
  %s2 = fadd double %s1, %m1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret double %s2
}

; 1 if a number at %off in one of the four structs of %d is not its index plus one
define i32 @wrong_double(ptr %d, i64 %off) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %bad = phi i32 [ 0, %entry ], [ %bad.next, %loop ]
  %begin = mul nuw nsw i64 %i, 16
  %at = add nuw nsw i64 %begin, %off
  %p = getelementptr inbounds i8, ptr %d, i64 %at
  %v = load double, ptr %p, align 4
  %next = add nuw nsw i64 %i, 1
  %want = uitofp i64 %next to double
  %differs = fcmp une double %v, %want
  %bad.next = select i1 %differs, i32 1, i32 %bad
  %done = icmp eq i64 %next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %bad.next
}

define i32 @wrong_float(ptr %d, i64 %off) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %bad = phi i32 [ 0, %entry ], [ %bad.next, %loop ]
  %begin = mul nuw nsw i64 %i, 16
  %at = add nuw nsw i64 %begin, %off
  %p = getelementptr inbounds i8, ptr %d, i64 %at
  %v = load float, ptr %p, align 4
  %next = add nuw nsw i64 %i, 1
  %want = uitofp i64 %next to float
  %differs = fcmp une float %v, %want
  %bad.next = select i1 %differs, i32 1, i32 %bad
  %done = icmp eq i64 %next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret i32 %bad.next
}

define i32 @main() {
entry:
  %first.a = alloca [64 x i8], align 16
  %first.d1 = alloca [64 x i8], align 16
  %first.d2 = alloca [64 x i8], align 16
  %first.d3 = alloca [64 x i8], align 16
  %last.a = alloca [64 x i8], align 16
  %last.d1 = alloca [64 x i8], align 16
  %last.d2 = alloca [64 x i8], align 16
  %last.d3 = alloca [64 x i8], align 16
  %around.a = alloca [64 x i8], align 16
  %around.d1 = alloca [64 x i8], align 16
  %around.d2 = alloca [64 x i8], align 16
  %around.d3 = alloca [64 x i8], align 16
  call void @llvm.memset.p0.i64(ptr align 16 %first.a, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %first.d1, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %first.d2, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %first.d3, i8 0, i64 64, i1 false)
  call void (...) @__enzyme_autodiff(ptr @first, metadata !"enzyme_width", i64 3, metadata !"enzyme_dup", ptr %first.a, ptr %first.d1, ptr %first.d2, ptr %first.d3, metadata !"enzyme_const", i64 4)
  %w1 = call i32 @wrong_double(ptr %first.d1, i64 0)
  %r1 = or i32 0, %w1
  %w2 = call i32 @wrong_double(ptr %first.d2, i64 0)
  %r2 = or i32 %r1, %w2
  %w3 = call i32 @wrong_double(ptr %first.d3, i64 0)
  %r3 = or i32 %r2, %w3
  call void @llvm.memset.p0.i64(ptr align 16 %last.a, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %last.d1, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %last.d2, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %last.d3, i8 0, i64 64, i1 false)
  call void (...) @__enzyme_autodiff(ptr @last, metadata !"enzyme_width", i64 3, metadata !"enzyme_dup", ptr %last.a, ptr %last.d1, ptr %last.d2, ptr %last.d3, metadata !"enzyme_const", i64 4)
  %w4 = call i32 @wrong_double(ptr %last.d1, i64 8)
  %r4 = or i32 %r3, %w4
  %w5 = call i32 @wrong_double(ptr %last.d2, i64 8)
  %r5 = or i32 %r4, %w5
  %w6 = call i32 @wrong_double(ptr %last.d3, i64 8)
  %r6 = or i32 %r5, %w6
  call void @llvm.memset.p0.i64(ptr align 16 %around.a, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %around.d1, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %around.d2, i8 0, i64 64, i1 false)
  call void @llvm.memset.p0.i64(ptr align 16 %around.d3, i8 0, i64 64, i1 false)
  call void (...) @__enzyme_autodiff(ptr @around, metadata !"enzyme_width", i64 3, metadata !"enzyme_dup", ptr %around.a, ptr %around.d1, ptr %around.d2, ptr %around.d3, metadata !"enzyme_const", i64 4)
  %w7 = call i32 @wrong_float(ptr %around.d1, i64 0)
  %r7 = or i32 %r6, %w7
  %w8 = call i32 @wrong_float(ptr %around.d2, i64 0)
  %r8 = or i32 %r7, %w8
  %w9 = call i32 @wrong_float(ptr %around.d3, i64 0)
  %r9 = or i32 %r8, %w9
  %w10 = call i32 @wrong_double(ptr %around.d1, i64 8)
  %r10 = or i32 %r9, %w10
  %w11 = call i32 @wrong_double(ptr %around.d2, i64 8)
  %r11 = or i32 %r10, %w11
  %w12 = call i32 @wrong_double(ptr %around.d3, i64 8)
  %r12 = or i32 %r11, %w12
  ret i32 %r12
}
