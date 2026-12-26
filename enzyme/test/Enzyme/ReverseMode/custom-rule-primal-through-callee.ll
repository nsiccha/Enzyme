; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %opt -passes="default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; A function that only writes through an argument does not need the primal of it
; in the reverse pass, so Enzyme passes undef there. A registered rule can need
; it: @square_grad reads the result, and @square_aug writes it when both passes
; run at once. Enzyme kept the primal for a direct call of the rule only, not
; for @middle, which hands its argument on to the rule. Nor may the derivative
; of @middle promise that it only writes through the argument (writeonly), or
; the optimizer could delete the result before the rule reads it. The rules are
; optnone, so that the optimizer goes by the promises alone.
;
; @apart needs the result of the call in the reverse pass, so @middle is split.
; @together does not, and runs both passes of @middle in its reverse pass.
;
; @ignored passes a factor that @scaled ignores (readnone) and its rule reads.
;
; @plain_middle calls no rule. Its reverse pass still gets undef. So does that of
; @shared_middle: Enzyme.jl puts enzyme_preserve_primal on @shared so that the
; primals of a direct call to it are kept, not because @shared had a rule.

@__enzyme_register_gradient_square = global [3 x ptr] [ptr @square, ptr @square_aug, ptr @square_grad]
@__enzyme_register_gradient_scaled = global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_grad]
@enzyme_dup = external global i32
@format = private constant [9 x i8] c"%s %.0f\0A\00"
@name.apart = private constant [6 x i8] c"apart\00"
@name.together = private constant [9 x i8] c"together\00"
@name.ignored = private constant [8 x i8] c"ignored\00"
@name.plain = private constant [6 x i8] c"plain\00"
@name.shared = private constant [7 x i8] c"shared\00"

define internal void @square(ptr nocapture readonly %x, ptr nocapture writeonly %out) noinline {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret void
}

define internal ptr @square_aug(ptr %x, ptr %dx, ptr %out, ptr %dout) noinline {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret ptr null
}

; dx += 2 * out / x * dout
define internal void @square_grad(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %tape) noinline optnone {
  %v = load double, ptr %x, align 8
  %r = load double, ptr %out, align 8
  %d = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %twice = fmul double %r, 2.000000e+00
  %partial = fdiv double %twice, %v
  %add = fmul double %partial, %d
  %old = load double, ptr %dx, align 8
  %new = fadd double %old, %add
  store double %new, ptr %dx, align 8
  ret void
}

define internal void @middle(ptr nocapture readonly %x, ptr nocapture writeonly %out) noinline {
  call void @square(ptr %x, ptr %out)
  ret void
}

define internal void @scaled(ptr nocapture readonly %x, ptr nocapture writeonly %out, ptr nocapture readnone %f) noinline {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 7.000000e+00
  store double %r, ptr %out, align 8
  ret void
}

define internal ptr @scaled_aug(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %f, ptr %df) noinline {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, 7.000000e+00
  store double %r, ptr %out, align 8
  ret ptr null
}

; dx += f * dout
define internal void @scaled_grad(ptr %x, ptr %dx, ptr %out, ptr %dout, ptr %f, ptr %df, ptr %tape) noinline optnone {
  %c = load double, ptr %f, align 8
  %d = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %add = fmul double %c, %d
  %old = load double, ptr %dx, align 8
  %new = fadd double %old, %add
  store double %new, ptr %dx, align 8
  ret void
}

define internal void @scaled_middle(ptr nocapture readonly %x, ptr nocapture writeonly %out, ptr nocapture readnone %f) noinline {
  call void @scaled(ptr %x, ptr %out, ptr %f)
  ret void
}

define internal void @plain_middle(ptr nocapture readonly %x, ptr nocapture writeonly %out) noinline {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret void
}

define internal void @shared(ptr nocapture readonly %x, ptr nocapture writeonly %out) #0 {
  %v = load double, ptr %x, align 8
  %r = fmul double %v, %v
  store double %r, ptr %out, align 8
  ret void
}

define internal void @shared_middle(ptr nocapture readonly %x, ptr nocapture writeonly %out) noinline {
  call void @shared(ptr %x, ptr %out)
  ret void
}

define internal double @apart(ptr nocapture readonly %q) {
  %r = alloca double, align 8
  call void @middle(ptr %q, ptr %r)
  %v = load double, ptr %r, align 8
  %s = fmul double %v, %v
  ret double %s
}

define internal double @together(ptr nocapture readonly %q) {
  %r = alloca double, align 8
  call void @middle(ptr %q, ptr %r)
  %v = load double, ptr %r, align 8
  ret double %v
}

define internal double @ignored(ptr nocapture readonly %q) {
  %r = alloca double, align 8
  %k = alloca double, align 8
  store double 7.000000e+00, ptr %k, align 8
  call void @scaled_middle(ptr %q, ptr %r, ptr %k)
  %v = load double, ptr %r, align 8
  %s = fmul double %v, %v
  ret double %s
}

define internal double @plain(ptr nocapture readonly %q) {
  %r = alloca double, align 8
  call void @plain_middle(ptr %q, ptr %r)
  %v = load double, ptr %r, align 8
  %s = fmul double %v, %v
  ret double %s
}

define internal double @through_shared(ptr nocapture readonly %q) {
  %r = alloca double, align 8
  call void @shared_middle(ptr %q, ptr %r)
  %v = load double, ptr %r, align 8
  %s = fmul double %v, %v
  ret double %s
}

declare void @__enzyme_autodiff(ptr, ...)
declare i32 @printf(ptr, ...)

define i32 @main() {
  %q = alloca double, align 8
  %dq = alloca double, align 8
  store double 3.000000e+00, ptr %q, align 8
  store double 0.000000e+00, ptr %dq, align 8
  %dup = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_autodiff(ptr @apart, i32 %dup, ptr %q, ptr %dq)
  %a = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr @name.apart, double %a)
  store double 0.000000e+00, ptr %dq, align 8
  call void (ptr, ...) @__enzyme_autodiff(ptr @together, i32 %dup, ptr %q, ptr %dq)
  %b = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr @name.together, double %b)
  store double 0.000000e+00, ptr %dq, align 8
  call void (ptr, ...) @__enzyme_autodiff(ptr @plain, i32 %dup, ptr %q, ptr %dq)
  %c = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr @name.plain, double %c)
  store double 0.000000e+00, ptr %dq, align 8
  call void (ptr, ...) @__enzyme_autodiff(ptr @ignored, i32 %dup, ptr %q, ptr %dq)
  %d = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr @name.ignored, double %d)
  store double 0.000000e+00, ptr %dq, align 8
  call void (ptr, ...) @__enzyme_autodiff(ptr @through_shared, i32 %dup, ptr %q, ptr %dq)
  %e = load double, ptr %dq, align 8
  call i32 (ptr, ...) @printf(ptr @format, ptr @name.shared, double %e)
  ret i32 0
}

attributes #0 = { noinline "enzyme_preserve_primal"="enzymejl_shared_callee" }

; (q^2)^2 has the derivative 4 q^3 = 108, q^2 has 2 q = 6, (7 q)^2 has 98 q = 294
; EXEC: apart 108
; EXEC: together 6
; EXEC: plain 108
; EXEC: ignored 294
; EXEC: shared 108

; CHECK: define internal void @diffe{{apart.*}}(
; CHECK: call void @diffemiddle(ptr {{.*}}%q, ptr %"q'", ptr %r, ptr %"r'ipa", {{.*}})

; CHECK: define internal void @diffemiddle(ptr {{[^%]*}}%x, ptr {{[^%]*}}%"x'", ptr {{(nocapture |captures\(none\) )?}}%out, ptr {{[^%]*}}%"out'", {{.*}})
; CHECK: call void @square_grad(ptr %x, ptr %"x'", ptr %out, ptr %"out'", {{.*}})

; CHECK: define internal void @diffe{{together.*}}(
; CHECK: call void @diffemiddle{{.*}}(ptr {{.*}}%q, ptr %"q'", ptr %r, ptr %"r'ipa")

; CHECK: define internal void @diffe{{plain.*}}(
; CHECK: call void @diffeplain_middle(ptr {{.*}}%q, ptr %"q'", ptr undef, ptr %"r'ipa"{{.*}})

; CHECK: define internal void @diffe{{ignored.*}}(
; CHECK: call void @diffescaled_middle(ptr {{.*}}%q, ptr %"q'", ptr %r, ptr %"r'ipa", ptr %k{{.*}})

; CHECK: define internal void @diffescaled_middle(ptr {{[^%]*}}%x, ptr {{[^%]*}}%"x'", ptr {{(nocapture |captures\(none\) )?}}%out, ptr {{[^%]*}}%"out'", ptr {{(nocapture |captures\(none\) )?}}%f{{.*}})

; CHECK: define internal void @diffe{{through_shared.*}}(
; CHECK: call void @diffeshared_middle(ptr {{.*}}%q, ptr %"q'", ptr undef, ptr %"r'ipa"{{.*}})
