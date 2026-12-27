; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; An inactive call that only writes to memory of the function which the reverse
; pass does not need. The call stays as it is in the derivative, so the memory
; does, too. The program returns how many of the derivatives are wrong.

declare void @__enzyme_autodiff(...)

declare float @__enzyme_fwddiff(...)

define void @fill(ptr nocapture writeonly %p) #0 {
entry:
  store <2 x float> <float 7.0, float 7.0>, ptr %p, align 8
  ret void
}

define float @filled(ptr %x) {
entry:
  %a = alloca <2 x float>, align 8
  call void @fill(ptr %a)
  %h = load float, ptr %x, align 4
  %s = fmul float %h, %h
  store float %s, ptr %a, align 8
  %p = getelementptr inbounds float, ptr %a, i64 1
  %v0 = load float, ptr %a, align 8
  %v1 = load float, ptr %p, align 4
  %r = fadd float %v0, %v1
  ret float %r
}

define float @called(ptr %x) {
entry:
  %c = call float @filled(ptr %x)
  %r = fmul float %c, %c
  ret float %r
}

define i32 @main() {
entry:
  %x = alloca float, align 4
  %dx = alloca float, align 4
  store float 2.0, ptr %x, align 4
  store float 0.0, ptr %dx, align 4
  call void (...) @__enzyme_autodiff(ptr @filled, ptr %x, ptr %dx)
  %g0 = load float, ptr %dx, align 4
  store float 0.0, ptr %dx, align 4
  call void (...) @__enzyme_autodiff(ptr @called, ptr %x, ptr %dx)
  %g1 = load float, ptr %dx, align 4
  store float 1.0, ptr %dx, align 4
  %g2 = call float (...) @__enzyme_fwddiff(ptr @filled, ptr %x, ptr %dx)
  %b0 = fcmp une float %g0, 4.0
  %b1 = fcmp une float %g1, 88.0
  %b2 = fcmp une float %g2, 4.0
  %w0 = zext i1 %b0 to i32
  %w1 = zext i1 %b1 to i32
  %w2 = zext i1 %b2 to i32
  %s1 = add i32 %w0, %w1
  %s2 = add i32 %s1, %w2
  ret i32 %s2
}

attributes #0 = { noinline nofree nounwind willreturn "enzyme_inactive" }
