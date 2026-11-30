; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s; fi
;
; Which constant pointers are refused. @capture keeps the pointer it is given
; in a closure whose address it also stores in a global, so nothing is proven
; about the closure, and static activity has no derivative storage for the
; pointer.
;
; In the request for @own that pointer is a table of the differentiated code's
; own. It is constant, but it is not data of an enzyme_const argument of the
; request, so the mismatch stays the warning it was.
;
; In the request for @deep it is the enzyme_const weights, which reach
; @capture as an argument of a function below the differentiated one.
; Continuing would add derivatives to the weights: an error.

; CHECK: warning: {{.*}}in function preprocess_capture{{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; CHECK: error: {{.*}}in function preprocess_capture{{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; CHECK-SAME: This pointer leads to data of an enzyme_const argument
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct closure { const double **weights; double **x; long *n; };
;
; struct closure *published;
;
; __attribute__((noinline)) static double body(struct closure *c) {
;   const double *w = *c->weights;
;   double *x = *c->x;
;   long n = *c->n;
;   double s = 0;
;   for (long i = 0; i < n; i++) s += w[i] * x[i] * x[i];
;   return s;
; }
;
; /* Keeps the pointer it is given in a closure whose address it also stores in a
;    global, so nothing is proven about the closure. */
; __attribute__((noinline)) static double capture(double *x, const double *weights, long n) {
;   struct closure c = {&weights, &x, &n};
;   published = &c;
;   return body(&c);
; }
;
; /* The enzyme_const weights reach capture as an argument. */
; double deep(double *x, const double *weights, long n) {
;   return capture(x, weights, n);
; }
;
; /* capture receives a table of the differentiated code's own, which is constant
;    but not data of an enzyme_const argument. The weights are only read. */
; static const double table[3] = {0.5, 0.25, 2.0};
; double own(double *x, const double *weights, long n) {
;   return weights[0] * capture(x, table, n);
; }
;
; void request(double *x, double *dx, double *w) {
;   __enzyme_autodiff((void *)own, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   __enzyme_autodiff((void *)deep, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.closure = type { ptr, ptr, ptr }

@table = internal constant [3 x double] [double 5.000000e-01, double 2.500000e-01, double 2.000000e+00], align 16
@published = dso_local local_unnamed_addr global ptr null, align 8

; Function Attrs: nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable
define dso_local double @deep(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %call = tail call fastcc double @capture(ptr noundef %x, ptr noundef %weights, i64 noundef %n)
  ret double %call
}

; Function Attrs: nofree noinline nosync nounwind memory(readwrite, argmem: read, inaccessiblemem: none) uwtable
define internal fastcc double @capture(ptr noundef %x, ptr noundef %weights, i64 noundef %n) unnamed_addr #1 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #7
  store ptr %weights.addr, ptr %c, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  store ptr %c, ptr @published, align 8, !tbaa !5
  %call = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #7
  ret double %call
}

; Function Attrs: nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable
define dso_local double @own(ptr noundef %x, ptr nocapture noundef readonly %weights, i64 noundef %n) #0 {
entry:
  %0 = load double, ptr %weights, align 8, !tbaa !15
  %call = tail call fastcc double @capture(ptr noundef %x, ptr noundef nonnull @table, i64 noundef %n)
  %mul = fmul double %0, %call
  ret double %mul
}

; Function Attrs: nounwind uwtable
define dso_local void @request(ptr noundef %x, ptr noundef %dx, ptr noundef %w) local_unnamed_addr #2 {
entry:
  %call = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @own, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #7
  %call1 = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @deep, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #7
  ret void
}

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #3

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #4

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @body(ptr nocapture noundef readonly %c) unnamed_addr #5 {
entry:
  %0 = load ptr, ptr %c, align 8, !tbaa !11
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %x1 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %2 = load ptr, ptr %x1, align 8, !tbaa !13
  %3 = load ptr, ptr %2, align 8, !tbaa !5
  %n2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  %4 = load ptr, ptr %n2, align 8, !tbaa !14
  %5 = load i64, ptr %4, align 8, !tbaa !9
  %cmp14 = icmp sgt i64 %5, 0
  br i1 %cmp14, label %for.body, label %for.cond.cleanup

for.cond.cleanup:                                 ; preds = %for.body, %entry
  %s.0.lcssa = phi double [ 0.000000e+00, %entry ], [ %8, %for.body ]
  ret double %s.0.lcssa

for.body:                                         ; preds = %entry, %for.body
  %i.016 = phi i64 [ %inc, %for.body ], [ 0, %entry ]
  %s.015 = phi double [ %8, %for.body ], [ 0.000000e+00, %entry ]
  %arrayidx = getelementptr inbounds double, ptr %1, i64 %i.016
  %6 = load double, ptr %arrayidx, align 8, !tbaa !15
  %arrayidx3 = getelementptr inbounds double, ptr %3, i64 %i.016
  %7 = load double, ptr %arrayidx3, align 8, !tbaa !15
  %mul = fmul double %6, %7
  %8 = tail call double @llvm.fmuladd.f64(double %mul, double %7, double %s.015)
  %inc = add nuw nsw i64 %i.016, 1
  %exitcond.not = icmp eq i64 %inc, %5
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !19
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #4

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #6

attributes #0 = { nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { nofree noinline nosync nounwind memory(readwrite, argmem: read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #2 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #5 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #7 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3}

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!5 = !{!6, !6, i64 0}
!6 = !{!"any pointer", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"long", !7, i64 0}
!11 = !{!12, !6, i64 0}
!12 = !{!"closure", !6, i64 0, !6, i64 8, !6, i64 16}
!13 = !{!12, !6, i64 8}
!14 = !{!12, !6, i64 16}
!15 = !{!16, !16, i64 0}
!16 = !{!"double", !7, i64 0}
!17 = !{!18, !18, i64 0}
!18 = !{!"int", !7, i64 0}
!19 = distinct !{!19, !20, !21}
!20 = !{!"llvm.loop.mustprogress"}
!21 = !{!"llvm.loop.unroll.disable"}
