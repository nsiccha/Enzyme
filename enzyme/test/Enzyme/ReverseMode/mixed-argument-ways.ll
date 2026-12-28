; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; A function gets a number and a pointer in one argument. The derivative of the
; number has to reach the caller whichever way it goes in the function, also if
; the address of the function is taken (@by_address): its reverse is then made a
; second time, without the types that the caller knows. The program returns how
; many of the gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)

@x = internal global double 3.000000e+00
@dx = internal global double 0.000000e+00

define internal double @extract({ double, ptr } %c) noinline {
entry:
  %r = extractvalue { double, ptr } %c, 0
  ret double %r
}

define internal double @select({ double, ptr } %c) noinline {
entry:
  %k = extractvalue { double, ptr } %c, 1
  %n = icmp eq ptr %k, null
  %p = select i1 %n, { double, ptr } zeroinitializer, { double, ptr } %c
  %r = extractvalue { double, ptr } %p, 0
  ret double %r
}

define internal double @over({ double, ptr } %c) noinline {
entry:
  %p = insertvalue { double, ptr } %c, ptr null, 1
  %r = extractvalue { double, ptr } %p, 0
  ret double %r
}

define internal double @into({ double, ptr } %c) noinline {
entry:
  %p = insertvalue { i64, { double, ptr } } undef, { double, ptr } %c, 1
  %q = extractvalue { i64, { double, ptr } } %p, 1
  %r = extractvalue { double, ptr } %q, 0
  ret double %r
}

define internal double @onward({ double, ptr } %c) noinline {
entry:
  %r = call double @extract({ double, ptr } %c)
  ret double %r
}

define internal double @memory({ double, ptr } %c) noinline {
entry:
  %a = alloca { double, ptr }, align 8
  store { double, ptr } %c, ptr %a, align 8
  %p = load { double, ptr }, ptr %a, align 8
  %r = extractvalue { double, ptr } %p, 0
  ret double %r
}

define internal double @by_extract(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @extract({ double, ptr } %b)
  ret double %r
}

define internal double @by_select(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @select({ double, ptr } %b)
  ret double %r
}

define internal double @by_over(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @over({ double, ptr } %b)
  ret double %r
}

define internal double @by_into(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @into({ double, ptr } %b)
  ret double %r
}

define internal double @by_onward(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @onward({ double, ptr } %b)
  ret double %r
}

define internal double @by_memory(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @memory({ double, ptr } %b)
  ret double %r
}

define internal double @run(ptr %g, ptr %x) noinline {
entry:
  %r = call double @by_extract(ptr %x)
  ret double %r
}

define internal double @by_address(ptr %x) {
entry:
  %r = call double @run(ptr @extract, ptr %x)
  ret double %r
}

; Whether the gradient differs from 6. Clears it.
define internal i32 @wrong() noinline {
entry:
  %g = load double, ptr @dx, align 8
  store double 0.000000e+00, ptr @dx, align 8
  %w = fcmp une double %g, 6.000000e+00
  %r = zext i1 %w to i32
  ret i32 %r
}

define i32 @main() {
entry:
  %d_extract = call double (...) @__enzyme_autodiff(ptr @by_extract, ptr @x, ptr @dx)
  %w_extract = call i32 @wrong()
  %d_select = call double (...) @__enzyme_autodiff(ptr @by_select, ptr @x, ptr @dx)
  %w_select = call i32 @wrong()
  %s_select = add i32 %w_extract, %w_select
  %d_over = call double (...) @__enzyme_autodiff(ptr @by_over, ptr @x, ptr @dx)
  %w_over = call i32 @wrong()
  %s_over = add i32 %s_select, %w_over
  %d_into = call double (...) @__enzyme_autodiff(ptr @by_into, ptr @x, ptr @dx)
  %w_into = call i32 @wrong()
  %s_into = add i32 %s_over, %w_into
  %d_onward = call double (...) @__enzyme_autodiff(ptr @by_onward, ptr @x, ptr @dx)
  %w_onward = call i32 @wrong()
  %s_onward = add i32 %s_into, %w_onward
  %d_memory = call double (...) @__enzyme_autodiff(ptr @by_memory, ptr @x, ptr @dx)
  %w_memory = call i32 @wrong()
  %s_memory = add i32 %s_onward, %w_memory
  %d_address = call double (...) @__enzyme_autodiff(ptr @by_address, ptr @x, ptr @dx)
  %w_address = call i32 @wrong()
  %s_address = add i32 %s_memory, %w_address
  ret i32 %s_address
}
