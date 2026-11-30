; RUN: if [ %llvmver -ge 16 ]; then not %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s --check-prefix=ERROR; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-mixed-activity-error=0 -passes="enzyme" -S %s -o /dev/null 2>&1 | %FileCheck %s; fi
;
; Slots that must not be taken to hold constant data, although the
; enzyme_const weights are stored into them. A load that is wrongly marked
; inactive loses a derivative without a word, so each of these has to stay a
; reported mismatch: an error by default, since the weights are an
; enzyme_const argument, and the earlier warning with
; -enzyme-mixed-activity-error=0.
;
; @shared      one callee reads two closures, and the slot of the second holds
;              an active pointer: the load in the callee may read either slot.
; @overwritten a callee stores an active pointer into the slot.
; @written     active data is written through the constant pointer, which
;              enzyme_const does not differentiate; nothing is marked.
; @chosen      the slot receives the constant pointer or an active one.

; ERROR: error: {{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr

; CHECK: warning: {{.*}}in function preprocess_shared{{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; CHECK: warning: {{.*}}in function preprocess_overwritten{{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; CHECK: warning: {{.*}}in function preprocess_written{{.*}}Enzyme: Mismatched activity for:   store ptr %weights, ptr %weights.addr
; CHECK: warning: {{.*}}in function preprocess_chosen{{.*}}Enzyme: Mismatched activity for:   %{{.*}} = select i1 %{{.*}}, ptr %weights, ptr %x
;
; extern int enzyme_dup, enzyme_const;
; double __enzyme_autodiff(void *, ...);
;
; struct closure { const double **weights; double **x; long *n; };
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
; /* One callee reads two closures: one holds the constant weights, the other an
;    active pointer. */
; double shared(double *x, const double *weights, long n) {
;   struct closure a = {&weights, &x, &n};
;   const double *alias = x;
;   struct closure b = {&alias, &x, &n};
;   return body(&a) + body(&b);
; }
;
; /* A callee replaces the constant pointer in the slot by an active one. */
; __attribute__((noinline)) static void replace(struct closure *c) { *c->weights = *c->x; }
; double overwritten(double *x, const double *weights, long n) {
;   struct closure c = {&weights, &x, &n};
;   double before = body(&c);
;   replace(&c);
;   return before + body(&c);
; }
;
; /* Active data is written through the constant pointer. */
; __attribute__((noinline)) static void poke(struct closure *c) { ((double *)*c->weights)[0] = (*c->x)[0]; }
; double written(double *x, const double *weights, long n) {
;   struct closure c = {&weights, &x, &n};
;   poke(&c);
;   return body(&c);
; }
;
; /* The slot receives the constant pointer or an active one, by a runtime flag. */
; double chosen(double *x, const double *weights, long n) {
;   const double *either = n > 2 ? weights : x;
;   struct closure c = {&either, &x, &n};
;   return body(&c);
; }
;
; void request(double *x, double *dx, double *w) {
;   __enzyme_autodiff((void *)shared, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   __enzyme_autodiff((void *)overwritten, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   __enzyme_autodiff((void *)written, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
;   __enzyme_autodiff((void *)chosen, enzyme_dup, x, dx, enzyme_const, w, enzyme_const, 3L);
; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.closure = type { ptr, ptr, ptr }

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @shared(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %a = alloca %struct.closure, align 8
  %alias = alloca ptr, align 8
  %b = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %a) #8
  store ptr %weights.addr, ptr %a, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %a, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %a, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %alias) #8
  store ptr %x, ptr %alias, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %b) #8
  store ptr %alias, ptr %b, align 8, !tbaa !11
  %x5 = getelementptr inbounds %struct.closure, ptr %b, i64 0, i32 1
  store ptr %x.addr, ptr %x5, align 8, !tbaa !13
  %n6 = getelementptr inbounds %struct.closure, ptr %b, i64 0, i32 2
  store ptr %n.addr, ptr %n6, align 8, !tbaa !14
  %call = call fastcc double @body(ptr noundef nonnull %a)
  %call7 = call fastcc double @body(ptr noundef nonnull %b)
  %add = fadd double %call, %call7
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %b) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %alias) #8
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %a) #8
  ret double %add
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable
define internal fastcc double @body(ptr nocapture noundef readonly %c) unnamed_addr #2 {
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
  br i1 %exitcond.not, label %for.cond.cleanup, label %for.body, !llvm.loop !17
}

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

; Function Attrs: nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable
define dso_local double @overwritten(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #3 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #8
  store ptr %weights.addr, ptr %c, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  %call = call fastcc double @body(ptr noundef nonnull %c)
  call fastcc void @replace(ptr noundef nonnull %c)
  %call4 = call fastcc double @body(ptr noundef nonnull %c)
  %add = fadd double %call, %call4
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #8
  ret double %add
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(readwrite, inaccessiblemem: none) uwtable
define internal fastcc void @replace(ptr nocapture noundef readonly %c) unnamed_addr #4 {
entry:
  %x = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %0 = load ptr, ptr %x, align 8, !tbaa !13
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %2 = load ptr, ptr %c, align 8, !tbaa !11
  store ptr %1, ptr %2, align 8, !tbaa !5
  ret void
}

; Function Attrs: nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable
define dso_local double @written(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #3 {
entry:
  %x.addr = alloca ptr, align 8
  %weights.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store ptr %weights, ptr %weights.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #8
  store ptr %weights.addr, ptr %c, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  call fastcc void @poke(ptr noundef nonnull %c)
  %call = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #8
  ret double %call
}

; Function Attrs: mustprogress nofree noinline norecurse nosync nounwind willreturn memory(readwrite, inaccessiblemem: none) uwtable
define internal fastcc void @poke(ptr nocapture noundef readonly %c) unnamed_addr #4 {
entry:
  %x = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  %0 = load ptr, ptr %x, align 8, !tbaa !13
  %1 = load ptr, ptr %0, align 8, !tbaa !5
  %2 = load double, ptr %1, align 8, !tbaa !15
  %3 = load ptr, ptr %c, align 8, !tbaa !11
  %4 = load ptr, ptr %3, align 8, !tbaa !5
  store double %2, ptr %4, align 8, !tbaa !15
  ret void
}

; Function Attrs: nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable
define dso_local double @chosen(ptr noundef %x, ptr noundef %weights, i64 noundef %n) #0 {
entry:
  %x.addr = alloca ptr, align 8
  %n.addr = alloca i64, align 8
  %either = alloca ptr, align 8
  %c = alloca %struct.closure, align 8
  store ptr %x, ptr %x.addr, align 8, !tbaa !5
  store i64 %n, ptr %n.addr, align 8, !tbaa !9
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %either) #8
  %cmp = icmp sgt i64 %n, 2
  %cond = select i1 %cmp, ptr %weights, ptr %x
  store ptr %cond, ptr %either, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 24, ptr nonnull %c) #8
  store ptr %either, ptr %c, align 8, !tbaa !11
  %x2 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 1
  store ptr %x.addr, ptr %x2, align 8, !tbaa !13
  %n3 = getelementptr inbounds %struct.closure, ptr %c, i64 0, i32 2
  store ptr %n.addr, ptr %n3, align 8, !tbaa !14
  %call = call fastcc double @body(ptr noundef nonnull %c)
  call void @llvm.lifetime.end.p0(i64 24, ptr nonnull %c) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %either) #8
  ret double %call
}

; Function Attrs: nounwind uwtable
define dso_local void @request(ptr noundef %x, ptr noundef %dx, ptr noundef %w) local_unnamed_addr #5 {
entry:
  %call = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @shared, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #8
  %call1 = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @overwritten, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #8
  %call2 = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @written, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #8
  %call3 = tail call double (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @chosen, metadata !"enzyme_dup", ptr noundef %x, ptr noundef %dx, metadata !"enzyme_const", ptr noundef %w, metadata !"enzyme_const", i64 noundef 3) #8
  ret void
}

declare double @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #6

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare double @llvm.fmuladd.f64(double, double, double) #7

attributes #0 = { nofree nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #2 = { nofree noinline nosync nounwind memory(read, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #3 = { nofree nosync nounwind memory(readwrite, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #4 = { mustprogress nofree noinline norecurse nosync nounwind willreturn memory(readwrite, inaccessiblemem: none) uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #5 = { nounwind uwtable "min-legal-vector-width"="0" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #6 = { "no-trapping-math"="true" "stack-protector-buffer-size"="8" "target-cpu"="x86-64" "target-features"="+cx8,+fxsr,+mmx,+sse,+sse2,+x87" "tune-cpu"="generic" }
attributes #7 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #8 = { nounwind }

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
!17 = distinct !{!17, !18, !19}
!18 = !{!"llvm.loop.mustprogress"}
!19 = !{!"llvm.loop.unroll.disable"}
!20 = !{!21, !21, i64 0}
!21 = !{!"int", !7, i64 0}
