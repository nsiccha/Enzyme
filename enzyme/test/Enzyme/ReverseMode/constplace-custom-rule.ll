; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-mixed-activity-error=0 -passes="preserve-nvvm,enzyme" -S %s -o %t 2>&1 | %FileCheck %s --check-prefix=WARN && %FileCheck %s < %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s --check-prefix=ERROR; fi
;
; A context that keeps the enzyme_const scale beside the active x is passed by
; reference to a function with a custom rule, so Enzyme runs the rule's
; augmented forward pass and its reverse pass in place of the call, both as
; written. They receive the context and its shadow. The rule of @scaled never
; reads the shadow context, and reads the scale only from the primal one, so
; the slot of the context that holds the scale only ever holds constant data
; and the request is differentiated from copies in which the store into it
; asks for no derivative pointer. main returns 1 for a wrong gradient and 2
; for a changed scale.
;
; The reverse pass of the rule of @through_shadow adds the derivative through
; the shadow context, whose slot for the scale would never be written. That
; store stays a reported mismatch: an error by default, since the scale is an
; enzyme_const argument, and a warning with -enzyme-mixed-activity-error=0.
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct ctx { const double *scale; double *x; };
;
; __attribute__((noinline)) static void scaled(struct ctx *c, const double *x, double *out) {
;   *out = *c->scale * *x;
; }
; static void *scaled_aug(struct ctx *c, struct ctx *dc, const double *x, double *dx, double *out, double *dout) {
;   *out = *c->scale * *x;
;   return 0;
; }
; static void scaled_rev(struct ctx *c, struct ctx *dc, const double *x, double *dx, double *out, double *dout, void *tape) {
;   *dx += *c->scale * *dout;
;   *dout = 0;
; }
; void *__enzyme_register_gradient_scaled[3] = {(void *)scaled, (void *)scaled_aug, (void *)scaled_rev};
;
; /* @through_shadow and its augmented forward pass are those of @scaled. */
; static void through_shadow_rev(struct ctx *c, struct ctx *dc, const double *x, double *dx, double *out, double *dout, void *tape) {
;   *dc->x += *c->scale * *dout;
;   *dout = 0;
; }
;
; double ruled(double *x, const double *scale) {
;   struct ctx c = {scale, x};
;   double out;
;   scaled(&c, x, &out);
;   return out;
; }
; /* shadowread is ruled, calling through_shadow. */
;
; int main(void) {
;   double x = 3, dx = 0, scale = 2;
;   __enzyme_autodiff((void *)ruled, enzyme_dup, &x, &dx, enzyme_const, &scale);
;   if (dx != 2) return 1;
;   if (scale != 2) return 2;
;   return 0;
; }

; WARN-NOT: in function preprocess_ruled{{.*}}Mismatched activity
; WARN: warning: {{.*}}in function preprocess_shadowread{{.*}}Enzyme: Mismatched activity for:   store ptr %scale, ptr %c
; WARN-NOT: in function preprocess_ruled{{.*}}Mismatched activity

; ERROR: error: {{.*}}in function preprocess_shadowread{{.*}}Enzyme: Mismatched activity for:   store ptr %scale, ptr %c

; The request for @ruled is differentiated from copies; the rule's functions are
; not copied, since they run as written.
; CHECK: define internal {{.*}} @differuled.constplaces(
; CHECK-NOT: define {{.*}} @scaled.constplaces(
; CHECK-NOT: define {{.*}} @scaled_aug.constplaces(
; CHECK-NOT: define {{.*}} @scaled_rev.constplaces(

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.ctx = type { ptr, ptr }

@__enzyme_register_gradient_scaled = dso_local local_unnamed_addr global [3 x ptr] [ptr @scaled, ptr @scaled_aug, ptr @scaled_rev], align 16
@__enzyme_register_gradient_through_shadow = dso_local local_unnamed_addr global [3 x ptr] [ptr @through_shadow, ptr @scaled_aug, ptr @through_shadow_rev], align 16

define internal void @scaled(ptr nocapture noundef readonly %c, ptr nocapture noundef readonly %x, ptr nocapture noundef writeonly %out) #0 {
entry:
  %scale = load ptr, ptr %c, align 8
  %s = load double, ptr %scale, align 8
  %xv = load double, ptr %x, align 8
  %mul = fmul double %s, %xv
  store double %mul, ptr %out, align 8
  ret void
}

define internal noalias ptr @scaled_aug(ptr nocapture noundef readonly %c, ptr nocapture readnone %dc, ptr nocapture noundef readonly %x, ptr nocapture readnone %dx, ptr nocapture noundef writeonly %out, ptr nocapture readnone %dout) #1 {
entry:
  %scale = load ptr, ptr %c, align 8
  %s = load double, ptr %scale, align 8
  %xv = load double, ptr %x, align 8
  %mul = fmul double %s, %xv
  store double %mul, ptr %out, align 8
  ret ptr null
}

define internal void @scaled_rev(ptr nocapture noundef readonly %c, ptr nocapture readnone %dc, ptr nocapture readnone %x, ptr nocapture noundef %dx, ptr nocapture readnone %out, ptr nocapture noundef %dout, ptr nocapture readnone %tape) #1 {
entry:
  %scale = load ptr, ptr %c, align 8
  %s = load double, ptr %scale, align 8
  %d = load double, ptr %dout, align 8
  %dxv = load double, ptr %dx, align 8
  %acc = tail call double @llvm.fmuladd.f64(double %s, double %d, double %dxv)
  store double %acc, ptr %dx, align 8
  store double 0.000000e+00, ptr %dout, align 8
  ret void
}

define internal void @through_shadow(ptr nocapture noundef readonly %c, ptr nocapture noundef readonly %x, ptr nocapture noundef writeonly %out) #0 {
entry:
  %scale = load ptr, ptr %c, align 8
  %s = load double, ptr %scale, align 8
  %xv = load double, ptr %x, align 8
  %mul = fmul double %s, %xv
  store double %mul, ptr %out, align 8
  ret void
}

define internal void @through_shadow_rev(ptr nocapture noundef readonly %c, ptr nocapture noundef readonly %dc, ptr nocapture readnone %x, ptr nocapture readnone %dx, ptr nocapture readnone %out, ptr nocapture noundef %dout, ptr nocapture readnone %tape) #1 {
entry:
  %scale = load ptr, ptr %c, align 8
  %s = load double, ptr %scale, align 8
  %d = load double, ptr %dout, align 8
  %dx.addr = getelementptr inbounds %struct.ctx, ptr %dc, i64 0, i32 1
  %dxp = load ptr, ptr %dx.addr, align 8
  %dxv = load double, ptr %dxp, align 8
  %acc = tail call double @llvm.fmuladd.f64(double %s, double %d, double %dxv)
  store double %acc, ptr %dxp, align 8
  store double 0.000000e+00, ptr %dout, align 8
  ret void
}

define dso_local double @ruled(ptr noundef %x, ptr noundef %scale) #2 {
entry:
  %c = alloca %struct.ctx, align 8
  %out = alloca double, align 8
  store ptr %scale, ptr %c, align 8
  %x.addr = getelementptr inbounds %struct.ctx, ptr %c, i64 0, i32 1
  store ptr %x, ptr %x.addr, align 8
  call void @scaled(ptr noundef nonnull %c, ptr noundef %x, ptr noundef nonnull %out)
  %r = load double, ptr %out, align 8
  ret double %r
}

define dso_local double @shadowread(ptr noundef %x, ptr noundef %scale) #2 {
entry:
  %c = alloca %struct.ctx, align 8
  %out = alloca double, align 8
  store ptr %scale, ptr %c, align 8
  %x.addr = getelementptr inbounds %struct.ctx, ptr %c, i64 0, i32 1
  store ptr %x, ptr %x.addr, align 8
  call void @through_shadow(ptr noundef nonnull %c, ptr noundef %x, ptr noundef nonnull %out)
  %r = load double, ptr %out, align 8
  ret double %r
}

define dso_local void @dshadowread(ptr noundef %x, ptr noundef %dx, ptr noundef %scale) #3 {
entry:
  %call = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @shadowread, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %scale)
  ret void
}

define dso_local i32 @main() #3 {
entry:
  %x = alloca double, align 8
  %dx = alloca double, align 8
  %scale = alloca double, align 8
  store double 3.000000e+00, ptr %x, align 8
  store double 0.000000e+00, ptr %dx, align 8
  store double 2.000000e+00, ptr %scale, align 8
  %call = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @ruled, metadata !"enzyme_dup", ptr noundef nonnull %x, ptr noundef nonnull %dx, metadata !"enzyme_const", ptr noundef nonnull %scale)
  %d = load double, ptr %dx, align 8
  %right = fcmp oeq double %d, 2.000000e+00
  br i1 %right, label %check.scale, label %wrong

check.scale:
  %s = load double, ptr %scale, align 8
  %kept = fcmp oeq double %s, 2.000000e+00
  %ret = select i1 %kept, i32 0, i32 2
  ret i32 %ret

wrong:
  ret i32 1
}

declare double @__enzyme_autodiff(ptr noundef, ...)

declare double @llvm.fmuladd.f64(double, double, double) #4

attributes #0 = { noinline nounwind }
attributes #1 = { nounwind }
attributes #2 = { nounwind }
attributes #3 = { nounwind }
attributes #4 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
