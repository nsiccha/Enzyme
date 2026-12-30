; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Starting at 2, g squares its input three times. Its derivative is 1024.
; The recursive call passes g itself through the callback table. Check both
; widths in one module, so each table must refer to the correct derivative.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @__enzyme_autodiff(...)

define internal void @call(ptr %f, ptr %x) noinline {
  call void %f(ptr %x)
  ret void
}

define internal void @g(ptr %x) noinline {
entry:
  %v = load double, ptr %x, align 8
  %s = fmul double %v, %v
  store double %s, ptr %x, align 8
  %c = fcmp ogt double %s, 1.000000e+02
  br i1 %c, label %done, label %again
again:
  call void @call(ptr @g, ptr %x)
  br label %done
done:
  ret void
}

define void @f(ptr %x) {
  call void @g(ptr %x)
  ret void
}

define i32 @wrong(ptr %p, double %want) noinline {
  %v = load double, ptr %p, align 8
  %c = fcmp une double %v, %want
  %r = zext i1 %c to i32
  ret i32 %r
}

define i32 @main() {
  %x = alloca double, align 8
  %a = alloca double, align 8
  %b = alloca double, align 8
  store double 2.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %a, align 8
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %a)
  %w1 = call i32 @wrong(ptr %a, double 1.024000e+03)
  store double 2.000000e+00, ptr %x, align 8
  store double 1.000000e+00, ptr %a, align 8
  store double 3.000000e+00, ptr %b, align 8
  call void (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_width", i64 2, ptr %x, ptr %a, ptr %b)
  %w2 = call i32 @wrong(ptr %a, double 1.024000e+03)
  %w3 = call i32 @wrong(ptr %b, double 3.072000e+03)
  %err2 = or i32 %w1, %w2
  %err3 = or i32 %err2, %w3
  ret i32 %err3
}
