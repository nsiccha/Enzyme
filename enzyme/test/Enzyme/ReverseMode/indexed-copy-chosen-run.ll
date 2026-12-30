; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy at a[i + 1].val where a is one of two static arrays. LLVM moves the
; constant part into both addresses, so the base is a select in the middle of
; a record. The numbers in front say nothing about the copied bytes, which hold
; a pointer here.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   /* A stack machine. A slot has two weights and a value: a number or a pointer in plain bytes. Slot 0 is reserved. */
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*,...);
;   typedef struct { _Alignas(8) char data[8]; long kind; } Value;
;   #define NUM(v) (*(double*)(v).data)
;   #define ARR(v) (*(double**)(v).data)
;   typedef struct { double weight[2]; Value val; } Slot;
;   /* The registers are one of two static buffers, whose addresses then have the constant offset. */
;   static Slot A[4], B[4];
;   __attribute__((noinline)) static void choose(const Slot* restrict in, const int* restrict at, int n, int flag, double* restrict o) {
;     Slot* r = flag ? A : B;
;     for (int i = 0; i < n; i++) r[at[i] + 1].val = in[at[i + 2] + 1].val;
;     double s = 0;
;     for (int i = 0; i < n; i++) { double* p = ARR(r[at[i] + 1].val); s += p[0] * p[1] * (i + 1); }
;     NUM(r[1].val) = s; r[1].val.kind = 0;
;     *o = NUM(r[1].val) * NUM(r[1].val);
;   }
;   int at[4] = {1, 2, 0, 1}, flag = 1;
;   __attribute__((noinline)) static void set(Slot* s, double* p) { ARR(s->val) = p; s->val.kind = 1; }
;   int main(void) {
;     double x[2] = {1, 2}, y[2] = {3, 4}, dx[2] = {0}, dy[2] = {0}, o = 0, d = 1;
;     Slot in[3] = {0}, din[3] = {0};
;     set(&in[at[2] + 1], x); set(&in[at[3] + 1], y); set(&din[at[2] + 1], dx); set(&din[at[3] + 1], dy);
;     __enzyme_autodiff((void*)choose, enzyme_dup, in, din, enzyme_const, at, enzyme_const, 2, enzyme_const, flag, enzyme_dup, &o, &d);
;     if (dx[0] != 104 || dx[1] != 52 || dy[0] != 416 || dy[1] != 312) return 1;
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Slot = type { [2 x double], %struct.Value }
%struct.Value = type { [8 x i8], i64 }

@at = dso_local global [4 x i32] [i32 1, i32 2, i32 0, i32 1], align 16
@flag = dso_local local_unnamed_addr global i32 1, align 4
@__const.main.x = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 2.000000e+00], align 16
@__const.main.y = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 4.000000e+00], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4
@A = internal unnamed_addr global [4 x %struct.Slot] zeroinitializer, align 16
@B = internal unnamed_addr global [4 x %struct.Slot] zeroinitializer, align 16

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca [2 x double], align 16
  %2 = alloca [2 x double], align 16
  %3 = alloca [2 x double], align 16
  %4 = alloca [2 x double], align 16
  %5 = alloca double, align 8
  %6 = alloca double, align 8
  %7 = alloca [3 x %struct.Slot], align 16
  %8 = alloca [3 x %struct.Slot], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %1) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %1, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %2) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %2, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.y, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %3, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %4, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %5) #8
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %6) #8
  store double 1.000000e+00, ptr %6, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 96, ptr nonnull %7) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(96) %7, i8 0, i64 96, i1 false)
  call void @llvm.lifetime.start.p0(i64 96, ptr nonnull %8) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(96) %8, i8 0, i64 96, i1 false)
  %9 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @at, i64 0, i64 2), align 8, !tbaa !9
  %10 = add nsw i32 %9, 1
  %11 = sext i32 %10 to i64
  %12 = getelementptr inbounds [3 x %struct.Slot], ptr %7, i64 0, i64 %11
  call fastcc void @set(ptr noundef nonnull %12, ptr noundef nonnull %1)
  %13 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @at, i64 0, i64 3), align 4, !tbaa !9
  %14 = add nsw i32 %13, 1
  %15 = sext i32 %14 to i64
  %16 = getelementptr inbounds [3 x %struct.Slot], ptr %7, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %16, ptr noundef nonnull %2)
  %17 = getelementptr inbounds [3 x %struct.Slot], ptr %8, i64 0, i64 %11
  call fastcc void @set(ptr noundef nonnull %17, ptr noundef nonnull %3)
  %18 = getelementptr inbounds [3 x %struct.Slot], ptr %8, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %18, ptr noundef nonnull %4)
  %19 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %20 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  %21 = load i32, ptr @flag, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @choose, i32 noundef %19, ptr noundef nonnull %7, ptr noundef nonnull %8, i32 noundef %20, ptr noundef nonnull @at, i32 noundef %20, i32 noundef 2, i32 noundef %20, i32 noundef %21, i32 noundef %19, ptr noundef nonnull %5, ptr noundef nonnull %6) #8
  %22 = load double, ptr %3, align 16, !tbaa !5
  %23 = fcmp une double %22, 1.040000e+02
  %24 = getelementptr inbounds [2 x double], ptr %3, i64 0, i64 1
  %25 = load double, ptr %24, align 8
  %26 = fcmp une double %25, 5.200000e+01
  %27 = select i1 %23, i1 true, i1 %26
  %28 = load double, ptr %4, align 16
  %29 = fcmp une double %28, 4.160000e+02
  %30 = select i1 %27, i1 true, i1 %29
  %31 = getelementptr inbounds [2 x double], ptr %4, i64 0, i64 1
  %32 = load double, ptr %31, align 8
  %33 = fcmp une double %32, 3.120000e+02
  %34 = select i1 %30, i1 true, i1 %33
  %35 = zext i1 %34 to i32
  call void @llvm.lifetime.end.p0(i64 96, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 96, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %1) #8
  ret i32 %35
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #2

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #3

define internal fastcc void @set(ptr nocapture noundef writeonly %0, ptr noundef %1) unnamed_addr #4 {
  %3 = getelementptr inbounds %struct.Slot, ptr %0, i64 0, i32 1
  store ptr %1, ptr %3, align 8, !tbaa !11
  %4 = getelementptr inbounds %struct.Slot, ptr %0, i64 0, i32 1, i32 1
  store i64 1, ptr %4, align 8, !tbaa !13
  ret void
}

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #5

define internal void @choose(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef readonly %1, i32 noundef %2, i32 noundef %3, ptr noalias nocapture noundef writeonly %4) #6 {
  %6 = icmp eq i32 %3, 0
  %7 = select i1 %6, ptr getelementptr inbounds ([4 x %struct.Slot], ptr @B, i64 0, i64 1, i32 1), ptr getelementptr inbounds ([4 x %struct.Slot], ptr @A, i64 0, i64 1, i32 1)
  %8 = getelementptr %struct.Slot, ptr %0, i64 1, i32 1
  %9 = icmp sgt i32 %2, 0
  br i1 %9, label %10, label %27

10:                                               ; preds = %5
  %11 = zext i32 %2 to i64
  br label %15

12:                                               ; preds = %15
  br i1 %9, label %13, label %27

13:                                               ; preds = %12
  %14 = zext i32 %2 to i64
  br label %31

15:                                               ; preds = %10, %15
  %16 = phi i64 [ 0, %10 ], [ %25, %15 ]
  %17 = getelementptr inbounds i32, ptr %1, i64 %16
  %18 = load i32, ptr %17, align 4, !tbaa !9
  %19 = sext i32 %18 to i64
  %20 = getelementptr %struct.Slot, ptr %7, i64 %19
  %21 = getelementptr i32, ptr %17, i64 2
  %22 = load i32, ptr %21, align 4, !tbaa !9
  %23 = sext i32 %22 to i64
  %24 = getelementptr %struct.Slot, ptr %8, i64 %23
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %20, ptr noundef nonnull align 8 dereferenceable(16) %24, i64 16, i1 false), !tbaa.struct !17
  %25 = add nuw nsw i64 %16, 1
  %26 = icmp eq i64 %25, %11
  br i1 %26, label %12, label %15, !llvm.loop !20

27:                                               ; preds = %31, %5, %12
  %28 = phi double [ 0.000000e+00, %12 ], [ 0.000000e+00, %5 ], [ %46, %31 ]
  store double %28, ptr %7, align 16, !tbaa !5
  %29 = select i1 %6, ptr getelementptr inbounds ([4 x %struct.Slot], ptr @B, i64 0, i64 1, i32 1, i32 1), ptr getelementptr inbounds ([4 x %struct.Slot], ptr @A, i64 0, i64 1, i32 1, i32 1)
  store i64 0, ptr %29, align 8, !tbaa !13
  %30 = fmul double %28, %28
  store double %30, ptr %4, align 8, !tbaa !5
  ret void

31:                                               ; preds = %13, %31
  %32 = phi i64 [ 0, %13 ], [ %43, %31 ]
  %33 = phi double [ 0.000000e+00, %13 ], [ %46, %31 ]
  %34 = getelementptr inbounds i32, ptr %1, i64 %32
  %35 = load i32, ptr %34, align 4, !tbaa !9
  %36 = sext i32 %35 to i64
  %37 = getelementptr %struct.Slot, ptr %7, i64 %36
  %38 = load ptr, ptr %37, align 16, !tbaa !11
  %39 = load double, ptr %38, align 8, !tbaa !5
  %40 = getelementptr inbounds double, ptr %38, i64 1
  %41 = load double, ptr %40, align 8, !tbaa !5
  %42 = fmul double %39, %41
  %43 = add nuw nsw i64 %32, 1
  %44 = trunc i64 %43 to i32
  %45 = sitofp i32 %44 to double
  %46 = tail call double @llvm.fmuladd.f64(double %42, double %45, double %33)
  %47 = icmp eq i64 %43, %14
  br i1 %47, label %27, label %31, !llvm.loop !23
}

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare double @llvm.fmuladd.f64(double, double, double) #7

attributes #0 = { nounwind }
attributes #1 = { nounwind nocallback willreturn }
attributes #2 = { nounwind nocallback willreturn }
attributes #3 = { nounwind nocallback willreturn }
attributes #4 = { nounwind noinline willreturn }
attributes #5 = { nounwind }
attributes #6 = { nounwind noinline }
attributes #7 = { nounwind nocallback willreturn }
attributes #8 = { nounwind }


!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"int", !7, i64 0}
!11 = !{!12, !12, i64 0}
!12 = !{!"any pointer", !7, i64 0}
!13 = !{!14, !16, i64 24}
!14 = !{!"", !7, i64 0, !15, i64 16}
!15 = !{!"", !7, i64 0, !16, i64 8}
!16 = !{!"long", !7, i64 0}
!17 = !{i64 0, i64 8, !18, i64 8, i64 8, !19}
!18 = !{!7, !7, i64 0}
!19 = !{!16, !16, i64 0}
!20 = distinct !{!20, !21, !22}
!21 = !{!"llvm.loop.mustprogress"}
!22 = !{!"llvm.loop.unroll.disable"}
!23 = distinct !{!23, !21, !22}
