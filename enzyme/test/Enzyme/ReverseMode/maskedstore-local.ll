; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; A masked store into memory of the function that the reverse pass does not need.
; From LLVM 16 on, its pointer is marked as written to and not captured. The store
; stays in the derivative, so the memory does, too. The mask is constant or known
; when the program runs, the stored value active or constant, and the function may
; be called by another one that uses what it returns. The program returns how many
; of the gradients are wrong.

declare void @llvm.masked.store.v2f32.p0(<2 x float>, ptr, i32, <2 x i1>)

declare void @__enzyme_autodiff(...)

define float @fixed(ptr %x) {
entry:
  %a = alloca <2 x float>, align 8
  %h = load <2 x float>, ptr %x, align 4
  %s = fmul <2 x float> %h, %h
  call void @llvm.masked.store.v2f32.p0(<2 x float> %s, ptr %a, i32 4, <2 x i1> <i1 true, i1 true>)
  %p = getelementptr inbounds float, ptr %a, i64 1
  %v = load float, ptr %p, align 4
  ret float %v
}

define float @chosen(ptr %x, i1 %first) {
entry:
  %a = alloca <2 x float>, align 8
  %h = load <2 x float>, ptr %x, align 4
  store <2 x float> %h, ptr %a, align 8
  %s = fmul <2 x float> %h, %h
  %second = xor i1 %first, true
  %m0 = insertelement <2 x i1> undef, i1 %first, i32 0
  %m1 = insertelement <2 x i1> %m0, i1 %second, i32 1
  call void @llvm.masked.store.v2f32.p0(<2 x float> %s, ptr %a, i32 4, <2 x i1> %m1)
  %p = getelementptr inbounds float, ptr %a, i64 1
  %v0 = load float, ptr %a, align 8
  %v1 = load float, ptr %p, align 4
  %r = fadd float %v0, %v1
  ret float %r
}

define float @constant(ptr %x) {
entry:
  %a = alloca <2 x float>, align 8
  %h = load <2 x float>, ptr %x, align 4
  store <2 x float> %h, ptr %a, align 8
  call void @llvm.masked.store.v2f32.p0(<2 x float> <float 5.0, float 5.0>, ptr %a, i32 4, <2 x i1> <i1 true, i1 false>)
  %p = getelementptr inbounds float, ptr %a, i64 1
  %v0 = load float, ptr %a, align 8
  %v1 = load float, ptr %p, align 4
  %r = fadd float %v0, %v1
  ret float %r
}

define float @looped(ptr %x) {
entry:
  %a = alloca [4 x float], align 8
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %next = add nuw nsw i64 %i, 1
  %h = load <2 x float>, ptr %x, align 4
  %s = fmul <2 x float> %h, %h
  %at = getelementptr inbounds <2 x float>, ptr %a, i64 %i
  call void @llvm.masked.store.v2f32.p0(<2 x float> %s, ptr %at, i32 4, <2 x i1> <i1 true, i1 true>)
  %more = icmp ult i64 %next, 2
  br i1 %more, label %loop, label %done

done:
  %p = getelementptr inbounds float, ptr %a, i64 2
  %v0 = load float, ptr %a, align 8
  %v2 = load float, ptr %p, align 4
  %r = fadd float %v0, %v2
  ret float %r
}

define float @called(ptr %x, i1 %first) {
entry:
  %c = call float @chosen(ptr %x, i1 %first)
  %r = fmul float %c, %c
  ret float %r
}

; Whether the gradient of a function at (2, 3) is not (%d0, %d1).
define i32 @wrong(ptr %dx, float %d0, float %d1) {
entry:
  %q = getelementptr inbounds float, ptr %dx, i64 1
  %g0 = load float, ptr %dx, align 4
  %g1 = load float, ptr %q, align 4
  %w0 = fcmp une float %g0, %d0
  %w1 = fcmp une float %g1, %d1
  %w = or i1 %w0, %w1
  %r = zext i1 %w to i32
  store <2 x float> zeroinitializer, ptr %dx, align 4
  ret i32 %r
}

define i32 @main() {
entry:
  %x = alloca <2 x float>, align 8
  %dx = alloca <2 x float>, align 8
  store <2 x float> <float 2.0, float 3.0>, ptr %x, align 8
  store <2 x float> zeroinitializer, ptr %dx, align 8
  call void (...) @__enzyme_autodiff(ptr @fixed, ptr %x, ptr %dx)
  %w0 = call i32 @wrong(ptr %dx, float 0.0, float 6.0)
  call void (...) @__enzyme_autodiff(ptr @chosen, ptr %x, ptr %dx, i1 true)
  %w1 = call i32 @wrong(ptr %dx, float 4.0, float 1.0)
  call void (...) @__enzyme_autodiff(ptr @chosen, ptr %x, ptr %dx, i1 false)
  %w2 = call i32 @wrong(ptr %dx, float 1.0, float 6.0)
  call void (...) @__enzyme_autodiff(ptr @constant, ptr %x, ptr %dx)
  %w3 = call i32 @wrong(ptr %dx, float 0.0, float 1.0)
  call void (...) @__enzyme_autodiff(ptr @looped, ptr %x, ptr %dx)
  %w4 = call i32 @wrong(ptr %dx, float 8.0, float 0.0)
  call void (...) @__enzyme_autodiff(ptr @called, ptr %x, ptr %dx, i1 true)
  %w5 = call i32 @wrong(ptr %dx, float 56.0, float 14.0)
  %s1 = add i32 %w0, %w1
  %s2 = add i32 %s1, %w2
  %s3 = add i32 %s2, %w3
  %s4 = add i32 %s3, %w4
  %s5 = add i32 %s4, %w5
  ret i32 %s5
}
