; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="preserve-nvvm,enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s; fi
;
; Enzyme passes the argument itself for the shadow of a constant argument of
; a custom rule, so a pointer the rule stores through that shadow may be kept
; in the argument. Here the augmented forward pass of the rule of @keep stores
; the active x through the shadow of the box whose slot holds the
; enzyme_const scale. The slot may then hold x, so it is not proven to hold
; constant data, and storing the scale into it stays a reported mismatch.
;
; CHECK: error: {{.*}}in function preprocess_f{{.*}}Enzyme: Mismatched activity for:   store ptr %scale, ptr %b
;
; // The augmented forward pass of a custom rule stores the active x through the
; // shadow of a box whose own slot holds the enzyme_const scale. Enzyme passes
; // the box itself for the shadow of a constant box, so the store may replace
; // the scale in the box, and the slot does not only hold constant data.
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct box { const double *p; };
;
; __attribute__((noinline)) static void keep(struct box *b, const double *x) {
;   if (*x != *x) b->p = 0;
; }
; static void *keep_aug(struct box *b, struct box *db, const double *x, const double *dx) {
;   db->p = x;
;   return 0;
; }
; static void keep_rev(struct box *b, struct box *db, const double *x, const double *dx, void *tape) {}
; void *__enzyme_register_gradient_keep[3] = {(void *)keep, (void *)keep_aug, (void *)keep_rev};
;
; double f(const double *x, const double *scale) {
;   struct box b = {scale};
;   keep(&b, x);
;   return *b.p * *x;
; }
;
; int main(void) {
;   double x = 3, dx = 0, scale = 2;
;   __enzyme_autodiff((void *)f, enzyme_dup, &x, &dx, enzyme_const, &scale);
;   return 0;
; }

; ModuleID = 'rule-shadow-self.c'
source_filename = "rule-shadow-self.c"
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-pc-linux-gnu"

%struct.box = type { ptr }

@__enzyme_register_gradient_keep = dso_local local_unnamed_addr global [3 x ptr] [ptr @keep, ptr @keep_aug, ptr @keep_rev], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite) uwtable
define internal void @keep(ptr nocapture noundef writeonly %0, ptr nocapture noundef readonly %1) #0 {
  %3 = load double, ptr %1, align 8, !tbaa !5
  %4 = fcmp uno double %3, 0.000000e+00
  br i1 %4, label %5, label %6

5:                                                ; preds = %2
  store ptr null, ptr %0, align 8, !tbaa !9
  br label %6

6:                                                ; preds = %5, %2
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: write) uwtable
define internal noalias noundef ptr @keep_aug(ptr nocapture readnone %b, ptr nocapture noundef writeonly %db, ptr noundef %x, ptr nocapture readnone %dx) #1 {
  store ptr %x, ptr %db, align 8, !tbaa !9
  ret ptr null
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(none) uwtable
define internal void @keep_rev(ptr nocapture readnone %0, ptr nocapture readnone %1, ptr nocapture readnone %2, ptr nocapture readnone %3, ptr nocapture readnone %4) #2 {
  ret void
}

; Function Attrs: mustprogress nofree norecurse nosync nounwind willreturn memory(read, argmem: readwrite, inaccessiblemem: none) uwtable
define dso_local double @f(ptr nocapture noundef readonly %x, ptr noundef %scale) #3 {
  %b = alloca %struct.box, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %b) #7
  store ptr %scale, ptr %b, align 8, !tbaa !9
  call void @keep(ptr noundef nonnull %b, ptr noundef %x)
  %p = load ptr, ptr %b, align 8, !tbaa !9
  %pv = load double, ptr %p, align 8, !tbaa !5
  %xv = load double, ptr %x, align 8, !tbaa !5
  %r = fmul double %pv, %xv
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %b) #7
  ret double %r
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #4

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #4

; Function Attrs: nounwind uwtable
define dso_local noundef i32 @main() local_unnamed_addr #5 {
  %1 = alloca double, align 8
  %2 = alloca double, align 8
  %3 = alloca double, align 8
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %1) #7
  store double 3.000000e+00, ptr %1, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %2) #7
  store double 0.000000e+00, ptr %2, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %3) #7
  store double 2.000000e+00, ptr %3, align 8, !tbaa !5
  %4 = load i32, ptr @enzyme_dup, align 4, !tbaa !12
  %5 = load i32, ptr @enzyme_const, align 4, !tbaa !12
  %6 = call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @f, i32 noundef %4, ptr noundef nonnull %1, ptr noundef nonnull %2, i32 noundef %5, ptr noundef nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %3) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %2) #7
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %1) #7
  ret i32 0
}

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

attributes #0 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(argmem: readwrite) uwtable }
attributes #1 = { mustprogress nofree norecurse nosync nounwind willreturn memory(argmem: write) uwtable }
attributes #2 = { mustprogress nofree norecurse nosync nounwind willreturn memory(none) uwtable }
attributes #3 = { mustprogress nofree norecurse nosync nounwind willreturn memory(read, argmem: readwrite, inaccessiblemem: none) uwtable }
attributes #4 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #5 = { nounwind uwtable }
attributes #7 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !11, i64 0}
!10 = !{!"box", !11, i64 0}
!11 = !{!"any pointer", !7, i64 0}
!12 = !{!13, !13, i64 0}
!13 = !{!"int", !7, i64 0}
