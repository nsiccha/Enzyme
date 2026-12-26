; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Two things a derivative must not do with a pointer argument that its function
; only writes through, at an address that a call returned:
;
; - Get undef in place of the argument. The derivative leaves out the writes to
;   an argument whose primal is not needed only where it can trace the address
;   back to the argument. It keeps the others, and would write to an address
;   computed from undef.
; - Claim not to capture the shadow of the argument. The augmented forward pass
;   returns the shadow of the address in its tape, for the reverse pass to use.

@fmt = private unnamed_addr constant [10 x i8] c"%s %g %g\0A\00"
@n1 = private unnamed_addr constant [9 x i8] c"returned\00"
@n2 = private unnamed_addr constant [7 x i8] c"nested\00"
@n3 = private unnamed_addr constant [9 x i8] c"selected\00"
@n4 = private unnamed_addr constant [7 x i8] c"direct\00"
@n5 = private unnamed_addr constant [6 x i8] c"taped\00"

declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)

define internal ptr @next(ptr readnone %p) noinline nounwind willreturn readnone {
  %q = getelementptr inbounds i8, ptr %p, i64 8
  ret ptr %q
}

define internal void @returned(ptr nocapture readonly %s, ptr nocapture writeonly %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %p = call ptr @next(ptr %r)
  store double %y, ptr %p, align 8
  ret void
}

define internal void @nested(ptr nocapture readonly %s, ptr nocapture writeonly %r) noinline nounwind willreturn {
  call void @returned(ptr %s, ptr %r)
  ret void
}

define internal void @selected(ptr nocapture readonly %s, ptr nocapture writeonly %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %c = fcmp ogt double %x, 0.0
  %q = getelementptr inbounds i8, ptr %r, i64 8
  %p = select i1 %c, ptr %q, ptr %r
  store double %y, ptr %p, align 8
  ret void
}

define internal void @direct(ptr nocapture readonly %s, ptr nocapture writeonly %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %p = getelementptr inbounds i8, ptr %r, i64 8
  store double %y, ptr %p, align 8
  ret void
}

define internal double @freturned(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @returned(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal double @fnested(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @nested(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal double @fselected(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @selected(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal double @fdirect(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @direct(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

; The square needs the value that the call left in memory, so the call runs in
; the forward pass and hands a tape to the reverse pass.
define internal double @ftaped(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @returned(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  %w = fmul double %v, %v
  ret double %w
}

define internal void @report(ptr %name, double %v, ptr %ds) noinline {
  %g = load double, ptr %ds, align 8
  %c = call i32 (ptr, ...) @printf(ptr @fmt, ptr %name, double %v, double %g)
  store double 0.0, ptr %ds, align 8
  ret void
}

define i32 @main() {
  %s = alloca double, align 8
  %ds = alloca double, align 8
  store double 3.0, ptr %s, align 8
  store double 0.0, ptr %ds, align 8

  %v1 = call double @freturned(ptr %s)
  %d1 = call double (...) @__enzyme_autodiff(ptr @freturned, ptr %s, ptr %ds)
  call void @report(ptr @n1, double %v1, ptr %ds)

  %v2 = call double @fnested(ptr %s)
  %d2 = call double (...) @__enzyme_autodiff(ptr @fnested, ptr %s, ptr %ds)
  call void @report(ptr @n2, double %v2, ptr %ds)

  %v3 = call double @fselected(ptr %s)
  %d3 = call double (...) @__enzyme_autodiff(ptr @fselected, ptr %s, ptr %ds)
  call void @report(ptr @n3, double %v3, ptr %ds)

  %v4 = call double @fdirect(ptr %s)
  %d4 = call double (...) @__enzyme_autodiff(ptr @fdirect, ptr %s, ptr %ds)
  call void @report(ptr @n4, double %v4, ptr %ds)

  %v5 = call double @ftaped(ptr %s)
  %d5 = call double (...) @__enzyme_autodiff(ptr @ftaped, ptr %s, ptr %ds)
  call void @report(ptr @n5, double %v5, ptr %ds)
  ret i32 0
}

; CHECK-LABEL: define internal void @diffefreturned(
; CHECK: call void @differeturned(ptr %s, ptr %"s'", ptr %r, ptr %"r'ipa")

; CHECK-LABEL: define internal void @diffefnested(
; CHECK: call void @diffenested(ptr %s, ptr %"s'", ptr %r, ptr %"r'ipa")

; CHECK-LABEL: define internal void @diffefselected(
; CHECK: call void @diffeselected(ptr %s, ptr %"s'", ptr %r, ptr %"r'ipa")

; CHECK-LABEL: define internal void @diffefdirect(
; CHECK: call void @diffedirect(ptr %s, ptr %"s'", ptr undef, ptr %"r'ipa")

; CHECK: define internal {{.*}} @augmented_returned(ptr {{(nocapture readonly|readonly captures\(none\))}} %s, ptr {{(nocapture|captures\(none\))}} %"s'", ptr {{[^%,]*}}%r, ptr %"r'")

; EXEC: returned 9 6
; EXEC-NEXT: nested 9 6
; EXEC-NEXT: selected 9 6
; EXEC-NEXT: direct 9 6
; EXEC-NEXT: taped 81 108
