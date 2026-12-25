; RUN: if [ %llvmver -ge 16 ]; then %opt %s %OPnewLoadEnzyme -passes="preserve-nvvm,enzyme,verify,preserve-nvvm-end" -S -o %t.ll && %lli %t.ll; fi

; Functions with a registered derivative get static structs that hold addresses: of a
; string, of an array of strings, of a place inside a string, and of a number.
; The shadow of such a struct holds the shadows of these globals, which have to be
; globals as well. Enzyme aborted instead (`cast<Constant>` in invertPointerM).
; main returns 0 if each derivative is right.

%text = type { double, ptr }
%texts = type { double, [2 x ptr] }
%inner = type { i32, ptr }
%nested = type { %inner, double }
%number = type { ptr, ptr }

@abc = private unnamed_addr constant [4 x i8] c"abc\00"
@de = private unnamed_addr constant [3 x i8] c"de\00"
@text = internal global %text { double 3.0, ptr @abc }
@texts = internal global %texts { double 5.0, [2 x ptr] [ptr @abc, ptr @de] }
@nested = internal global %nested { %inner { i32 1, ptr getelementptr (i8, ptr @abc, i64 2) }, double 7.0 }
@weight = internal global double 11.0
@number = internal global %number { ptr @weight, ptr @abc }

define internal double @scale_text(ptr %x, ptr %c) noinline {
  %v = load double, ptr %x
  %at = getelementptr inbounds i8, ptr %c, i64 0
  %s = load double, ptr %at
  %r = fmul double %v, %s
  ret double %r
}

define internal double @scale_texts(ptr %x, ptr %c) noinline {
  %v = load double, ptr %x
  %at = getelementptr inbounds i8, ptr %c, i64 0
  %s = load double, ptr %at
  %r = fmul double %v, %s
  ret double %r
}

define internal double @scale_nested(ptr %x, ptr %c) noinline {
  %v = load double, ptr %x
  %at = getelementptr inbounds i8, ptr %c, i64 16
  %s = load double, ptr %at
  %r = fmul double %v, %s
  ret double %r
}

define internal double @scale_number(ptr %x, ptr %c) noinline {
  %v = load double, ptr %x
  %w = load ptr, ptr %c
  %s = load double, ptr %w
  %r = fmul double %v, %s
  ret double %r
}

define internal { double, double } @fwd_text(ptr %x, ptr %dx, ptr %c, ptr %dc) {
  %r = call double @scale_text(ptr %x, ptr %c)
  %at = getelementptr inbounds i8, ptr %c, i64 0
  %s = load double, ptr %at
  %dv = load double, ptr %dx
  %d = fmul double %dv, %s
  %one = insertvalue { double, double } undef, double %r, 0
  %both = insertvalue { double, double } %one, double %d, 1
  ret { double, double } %both
}
@__enzyme_register_derivative_text = global [2 x ptr] [ptr @scale_text, ptr @fwd_text]

define internal { double, double } @fwd_texts(ptr %x, ptr %dx, ptr %c, ptr %dc) {
  %r = call double @scale_texts(ptr %x, ptr %c)
  %at = getelementptr inbounds i8, ptr %c, i64 0
  %s = load double, ptr %at
  %dv = load double, ptr %dx
  %d = fmul double %dv, %s
  %one = insertvalue { double, double } undef, double %r, 0
  %both = insertvalue { double, double } %one, double %d, 1
  ret { double, double } %both
}
@__enzyme_register_derivative_texts = global [2 x ptr] [ptr @scale_texts, ptr @fwd_texts]

define internal { double, double } @fwd_nested(ptr %x, ptr %dx, ptr %c, ptr %dc) {
  %r = call double @scale_nested(ptr %x, ptr %c)
  %at = getelementptr inbounds i8, ptr %c, i64 16
  %s = load double, ptr %at
  %dv = load double, ptr %dx
  %d = fmul double %dv, %s
  %one = insertvalue { double, double } undef, double %r, 0
  %both = insertvalue { double, double } %one, double %d, 1
  ret { double, double } %both
}
@__enzyme_register_derivative_nested = global [2 x ptr] [ptr @scale_nested, ptr @fwd_nested]

define internal { double, double } @fwd_number(ptr %x, ptr %dx, ptr %c, ptr %dc) {
  %r = call double @scale_number(ptr %x, ptr %c)
  %w = load ptr, ptr %c
  %s = load double, ptr %w
  %dv = load double, ptr %dx
  %d = fmul double %dv, %s
  %one = insertvalue { double, double } undef, double %r, 0
  %both = insertvalue { double, double } %one, double %d, 1
  ret { double, double } %both
}
@__enzyme_register_derivative_number = global [2 x ptr] [ptr @scale_number, ptr @fwd_number]

define internal double @f_text(ptr %x) {
  %r = call double @scale_text(ptr %x, ptr @text)
  ret double %r
}

define internal double @f_texts(ptr %x) {
  %r = call double @scale_texts(ptr %x, ptr @texts)
  ret double %r
}

define internal double @f_nested(ptr %x) {
  %r = call double @scale_nested(ptr %x, ptr @nested)
  ret double %r
}

; The derivative of @weight is needed before that of the struct that holds its
; address.
define internal double @f_number(ptr %x) {
  %v = load double, ptr %x
  %w = load double, ptr @weight
  %a = fmul double %v, %w
  %r = call double @scale_number(ptr %x, ptr @number)
  %sum = fadd double %a, %r
  ret double %sum
}

define i32 @main() {
  %x = alloca double
  store double 2.0, ptr %x
  %dx = alloca double
  store double 1.0, ptr %dx
  %g_text = call double (...) @__enzyme_fwddiff(ptr @f_text, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %ok_text = fcmp oeq double %g_text, 3.0
  %g_texts = call double (...) @__enzyme_fwddiff(ptr @f_texts, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %ok_texts = fcmp oeq double %g_texts, 5.0
  %g_nested = call double (...) @__enzyme_fwddiff(ptr @f_nested, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %ok_nested = fcmp oeq double %g_nested, 7.0
  %g_number = call double (...) @__enzyme_fwddiff(ptr @f_number, metadata !"enzyme_dup", ptr %x, ptr %dx)
  %ok_number = fcmp oeq double %g_number, 22.0
  %code_text = select i1 %ok_text, i32 0, i32 1
  %code_texts = select i1 %ok_texts, i32 0, i32 2
  %code_nested = select i1 %ok_nested, i32 0, i32 4
  %code_number = select i1 %ok_number, i32 0, i32 8
  %one = add i32 %code_text, %code_texts
  %two = add i32 %one, %code_nested
  %code = add i32 %two, %code_number
  ret i32 %code
}

declare double @__enzyme_fwddiff(...)
