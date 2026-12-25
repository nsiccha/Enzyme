; RUN: if [ %llvmver -ge 16 ]; then not %opt %s %OPnewLoadEnzyme -passes="enzyme" -S -o /dev/null 2>&1 | %FileCheck %s; fi

; A function without a definition or a rule gets a static struct that holds the
; address of a string. Enzyme says so, and does not abort.

%text = type { double, ptr }

@abc = private unnamed_addr constant [4 x i8] c"abc\00"
@text = internal global %text { double 3.0, ptr @abc }

declare ptr @make(ptr)

define double @f(ptr %x) {
  %p = call ptr @make(ptr @text)
  %s = load double, ptr %p
  %v = load double, ptr %x
  %r = fmul double %v, %s
  ret double %r
}

define double @df(ptr %x, ptr %dx) {
  %r = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx)
  ret double %r
}

declare double @__enzyme_autodiff(...)

; CHECK-NOT: Assertion
; CHECK: No augmented forward pass found for make
