; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; The forward and the reverse pass of @top are requested by different functions,
; and the rule of @scaled lies between them. Its augmented forward pass hands the
; shadow to a derivative that Enzyme has not generated yet when it makes the
; forward pass of @top: the rule may do anything with the shadow, so the forward
; pass allocates it and puts it in the tape. The derivative, generated next, does
; not use the shadow. The reverse pass must stay with the first answer, or
; nothing would free the allocation.

@__enzyme_register_gradient_scaled = global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_grad]
@enzyme_dup = external global i32
@fmt = private constant [17 x i8] c"dq %.0f o  %.0f\0A\00"
; top(q, out): s = q^2, r = 3 s (rule), out = r^2 = 9 q^4 ; d = 36 q^3 = 972 at 3
define internal void @top(ptr nocapture readonly %q, ptr nocapture writeonly %out) {
  %s = alloca double, align 8
  %r = alloca double, align 8
  %v = load double, ptr %q, align 8
  %m = fmul double %v, %v
  store double %m, ptr %s, align 8
  call void @scaled(ptr %s, ptr %r)
  %w = load double, ptr %r, align 8
  %y = fmul double %w, %w
  store double %y, ptr %out, align 8
  ret void
}
declare ptr @__enzyme_augmentfwd(ptr, ...)
declare void @__enzyme_reverse(ptr, ...)
declare void @__enzyme_fwddiff(ptr, ...)
declare i32 @printf(ptr, ...)
define internal ptr @drive_fwd(ptr %q, ptr %dq, ptr %o, ptr %do) noinline {
  %dup = load i32, ptr @enzyme_dup, align 4
  %t = call ptr (ptr, ...) @__enzyme_augmentfwd(ptr @top, i32 %dup, ptr %q, ptr %dq, i32 %dup, ptr %o, ptr %do)
  ret ptr %t
}
define internal void @peek(ptr nocapture readonly %x) noinline {
  ret void
}
define void @scaled(ptr nocapture readonly %s, ptr nocapture writeonly %out) noinline {
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  ret void
}
define internal ptr @scaled_aug(ptr %s, ptr %ds, ptr %out, ptr %dout) {
  %v = load double, ptr %s, align 8
  %m = fmul double %v, 3.000000e+00
  store double %m, ptr %out, align 8
  %dup = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_fwddiff(ptr @peek, i32 %dup, ptr %s, ptr %ds)
  %active = icmp ne ptr %ds, %s
  %bit = zext i1 %active to i64
  %tape = inttoptr i64 %bit to ptr
  ret ptr %tape
}
define internal void @scaled_grad(ptr %s, ptr %ds, ptr %out, ptr %dout, ptr %tape) {
  %g = load double, ptr %dout, align 8
  store double 0.000000e+00, ptr %dout, align 8
  %d = load double, ptr %ds, align 8
  %g3 = fmul double %g, 3.000000e+00
  %d1 = fadd double %d, %g3
  store double %d1, ptr %ds, align 8
  ret void
}
define internal void @drive_rev(ptr %q, ptr %dq, ptr %o, ptr %do, ptr %t) noinline {
  %dup = load i32, ptr @enzyme_dup, align 4
  call void (ptr, ...) @__enzyme_reverse(ptr @top, i32 %dup, ptr %q, ptr %dq, i32 %dup, ptr %o, ptr %do, ptr %t)
  ret void
}
define i32 @main() {
  %q = alloca double, align 8
  %dq = alloca double, align 8
  %o = alloca double, align 8
  %do = alloca double, align 8
  store double 3.000000e+00, ptr %q, align 8
  store double 0.000000e+00, ptr %dq, align 8
  store double 1.000000e+00, ptr %do, align 8
  %t = call ptr @drive_fwd(ptr %q, ptr %dq, ptr %o, ptr %do)
  call void @drive_rev(ptr %q, ptr %dq, ptr %o, ptr %do, ptr %t)
  %a = load double, ptr %dq, align 8
  %b = load double, ptr %o, align 8
  call i32 (ptr, ...) @printf(ptr @fmt, double %a, double %b)
  ret i32 0
}

; out = (3 q^2)^2 at 3 has the derivative 36 q^3
; EXEC: dq 972 o  729

; CHECK: define internal {{.*}}@augmented_top(
; CHECK: [[S:%"[^"]+'mi"]] = {{.*}}call {{.*}}@malloc(i64 8)
; CHECK: call ptr @scaled_aug(ptr {{[^,]*%[^,"]+}}, ptr {{[^,]*}}[[S]], {{.*}})

; CHECK: define internal void @diffetop(
; CHECK: [[RS:%"[^"]+'mi"]] = extractvalue {{.*}} %truetape
; CHECK: call void @scaled_grad(ptr {{[^,]*}}, ptr {{[^,]*}}[[RS]], {{.*}})
; CHECK: call void @free(ptr {{[^,]*}}[[RS]])
