; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then cat %s > %t.global; echo '@escaped = global ptr @inner' >> %t.global; not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %t.global -o /dev/null 2>&1 | %FileCheck %s --check-prefix=ESCAPED; fi
;
; A callee can be differentiated both as its own root and through a wrapper.
; The independent request takes @inner's address but cannot call the wrapper's
; specialized copy with other arguments. It must not turn its constant data
; into unknown data. Reverse and Forward derivatives are 12 and must leave
; the weight at 2.
; Before this repair, differentiating @outer failed on the store of %w.
;
; Actually publishing the callee's address must still prevent the proof: an
; unseen caller can supply active pointers. This keeps the original refusal
; rather than silently treating that memory as constant.
; ESCAPED: error: {{.*}}Enzyme: Mismatched activity for:   store ptr %w, ptr %c
;
target triple = "x86_64-unknown-linux-gnu"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

declare double @__enzyme_autodiff(ptr, ...)
declare double @__enzyme_fwddiff(ptr, ...)

define double @body(ptr %c) noinline {
  %w = load ptr, ptr %c
  %xp = getelementptr { ptr, ptr }, ptr %c, i64 0, i32 1
  %x = load ptr, ptr %xp
  %wv = load double, ptr %w
  %xv = load double, ptr %x
  %xx = fmul double %xv, %xv
  %r = fmul double %wv, %xx
  ret double %r
}

define double @inner(ptr %x, ptr %w) noinline {
  %c = alloca { ptr, ptr }
  store ptr %w, ptr %c
  %xp = getelementptr { ptr, ptr }, ptr %c, i64 0, i32 1
  store ptr %x, ptr %xp
  %r = call double @body(ptr %c)
  ret double %r
}

define double @outer(ptr %x, ptr %w) {
  %r = call double @inner(ptr %x, ptr %w)
  ret double %r
}

define i32 @main() {
  %x = alloca double
  %dx = alloca double
  %w = alloca double
  store double 3.0, ptr %x
  store double 0.0, ptr %dx
  store double 2.0, ptr %w
  %r1 = call double (ptr, ...) @__enzyme_autodiff(ptr @outer, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w)
  %d1 = load double, ptr %dx
  %w1 = load double, ptr %w
  %okd1 = fcmp oeq double %d1, 12.0
  %okw1 = fcmp oeq double %w1, 2.0
  store double 0.0, ptr %dx
  %r2 = call double (ptr, ...) @__enzyme_autodiff(ptr @inner, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w)
  %d2 = load double, ptr %dx
  %w2 = load double, ptr %w
  %okd2 = fcmp oeq double %d2, 12.0
  %okw2 = fcmp oeq double %w2, 2.0
  %ok1 = and i1 %okd1, %okw1
  %ok2 = and i1 %okd2, %okw2
  store double 1.0, ptr %dx
  %df1 = call double (ptr, ...) @__enzyme_fwddiff(ptr @outer, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w)
  %df2 = call double (ptr, ...) @__enzyme_fwddiff(ptr @inner, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %w)
  %w3 = load double, ptr %w
  %okdf1 = fcmp oeq double %df1, 12.0
  %okdf2 = fcmp oeq double %df2, 12.0
  %okw3 = fcmp oeq double %w3, 2.0
  %okdf = and i1 %okdf1, %okdf2
  %okf = and i1 %okdf, %okw3
  %okr = and i1 %ok1, %ok2
  %ok = and i1 %okr, %okf
  %exit = select i1 %ok, i32 0, i32 1
  ret i32 %exit
}
