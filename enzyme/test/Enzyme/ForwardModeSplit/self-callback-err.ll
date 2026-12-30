; RUN: if [ %llvmver -ge 15 ]; then sed '/; TWO$/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -S -o /dev/null 2>&1 | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then sed '/; ONE$/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -S -o /dev/null 2>&1 | FileCheck %s; fi

; Building the table for g needs the anonymous tape even before the
; derivative reaches the indirect call. Report the unsupported call at
; either width without aborting while building the recursive derivative.
; CHECK: Forward split mode cannot differentiate a call through a function pointer:   call void %f(ptr %x)

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare ptr @__enzyme_augmentfwd(...)
declare void @__enzyme_fwdsplit(...)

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

define void @differentiate(ptr %x, ptr %a, ptr %b) {
  %t = call ptr (...) @__enzyme_augmentfwd(ptr @f, ptr %x, ptr %a) ; ONE
  call void (...) @__enzyme_fwdsplit(ptr @f, ptr %x, ptr %a, ptr %t) ; ONE
  %u = call ptr (...) @__enzyme_augmentfwd(ptr @f, metadata !"enzyme_width", i64 2, ptr %x, ptr %a, ptr %b) ; TWO
  call void (...) @__enzyme_fwdsplit(ptr @f, metadata !"enzyme_width", i64 2, ptr %x, ptr %a, ptr %b, ptr %u) ; TWO
  ret void
}
