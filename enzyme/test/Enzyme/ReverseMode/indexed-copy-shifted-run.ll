; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; A copy at a[i + 1].val. LLVM moves the constant part into the base, and the
; address then has the type of the record around the copied one. Its numbers
; say nothing about the copied bytes, which hold a pointer here.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   /* A stack machine. A slot has two weights and a value: a number or a pointer in plain bytes. Slot 0 is reserved. */
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*,...);
;   typedef struct { _Alignas(8) char data[8]; long kind; } Value;
;   #define NUM(v) (*(double*)(v).data)
;   #define ARR(v) (*(double**)(v).data)
;   typedef struct { double weight[2]; Value val; } Slot;
;   __attribute__((noinline)) static void run(const Slot* restrict in, Slot* restrict r, const int* restrict at, int n, double* restrict o) {
;     for (int i = 0; i < n; i++) r[at[i] + 1].val = in[at[i + 2] + 1].val;
;     double s = 0;
;     for (int i = 0; i < n; i++) { double* p = ARR(r[at[i] + 1].val); s += p[0] * p[1] * (i + 1); }
;     NUM(r[1].val) = s; r[1].val.kind = 0;
;     *o = NUM(r[1].val) * NUM(r[1].val);
;   }
;   int at[4] = {1, 2, 0, 1};
;   __attribute__((noinline)) static void set(Slot* s, double* p) { ARR(s->val) = p; s->val.kind = 1; }
;   int main(void) {
;     double x[2] = {1, 2}, y[2] = {3, 4}, dx[2] = {0}, dy[2] = {0}, t[2] = {1, 1}, dt[2] = {0}, o = 0, d = 1;
;     Slot in[3] = {0}, din[3] = {0}, r[4] = {0}, dr[4] = {0};
;     set(&in[at[2] + 1], x); set(&in[at[3] + 1], y); set(&din[at[2] + 1], dx); set(&din[at[3] + 1], dy);
;     /* These pointers are valid, so that a lost shadow gives a wrong result and no crash. */
;     for (int i = 0; i < 2; i++) { set(&r[at[i] + 1], t); set(&dr[at[i] + 1], dt); }
;     __enzyme_autodiff((void*)run, enzyme_dup, in, din, enzyme_dup, r, dr, enzyme_const, at, enzyme_const, 2, enzyme_dup, &o, &d);
;     if (dx[0] != 104 || dx[1] != 52 || dy[0] != 416 || dy[1] != 312) return 1;
;     return 0;
;   }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Slot = type { [2 x double], %struct.Value }
%struct.Value = type { [8 x i8], i64 }

@at = dso_local global [4 x i32] [i32 1, i32 2, i32 0, i32 1], align 16
@__const.main.x = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 2.000000e+00], align 16
@__const.main.y = private unnamed_addr constant [2 x double] [double 3.000000e+00, double 4.000000e+00], align 16
@__const.main.t = private unnamed_addr constant [2 x double] [double 1.000000e+00, double 1.000000e+00], align 16
@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4

define dso_local i32 @main() local_unnamed_addr #0 {
  %1 = alloca [2 x double], align 16
  %2 = alloca [2 x double], align 16
  %3 = alloca [2 x double], align 16
  %4 = alloca [2 x double], align 16
  %5 = alloca [2 x double], align 16
  %6 = alloca [2 x double], align 16
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  %9 = alloca [3 x %struct.Slot], align 16
  %10 = alloca [3 x %struct.Slot], align 16
  %11 = alloca [4 x %struct.Slot], align 16
  %12 = alloca [4 x %struct.Slot], align 16
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %1) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %1, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.x, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %2) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %2, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.y, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %3) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %3, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %4) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %4, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %5, ptr noundef nonnull align 16 dereferenceable(16) @__const.main.t, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(16) %6, i8 0, i64 16, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #8
  store double 0.000000e+00, ptr %7, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #8
  store double 1.000000e+00, ptr %8, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 96, ptr nonnull %9) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(96) %9, i8 0, i64 96, i1 false)
  call void @llvm.lifetime.start.p0(i64 96, ptr nonnull %10) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(96) %10, i8 0, i64 96, i1 false)
  call void @llvm.lifetime.start.p0(i64 128, ptr nonnull %11) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(128) %11, i8 0, i64 128, i1 false)
  call void @llvm.lifetime.start.p0(i64 128, ptr nonnull %12) #8
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(128) %12, i8 0, i64 128, i1 false)
  %13 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @at, i64 0, i64 2), align 8, !tbaa !9
  %14 = add nsw i32 %13, 1
  %15 = sext i32 %14 to i64
  %16 = getelementptr inbounds [3 x %struct.Slot], ptr %9, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %16, ptr noundef nonnull %1)
  %17 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @at, i64 0, i64 3), align 4, !tbaa !9
  %18 = add nsw i32 %17, 1
  %19 = sext i32 %18 to i64
  %20 = getelementptr inbounds [3 x %struct.Slot], ptr %9, i64 0, i64 %19
  call fastcc void @set(ptr noundef nonnull %20, ptr noundef nonnull %2)
  %21 = getelementptr inbounds [3 x %struct.Slot], ptr %10, i64 0, i64 %15
  call fastcc void @set(ptr noundef nonnull %21, ptr noundef nonnull %3)
  %22 = getelementptr inbounds [3 x %struct.Slot], ptr %10, i64 0, i64 %19
  call fastcc void @set(ptr noundef nonnull %22, ptr noundef nonnull %4)
  %23 = load i32, ptr @at, align 16, !tbaa !9
  %24 = add nsw i32 %23, 1
  %25 = sext i32 %24 to i64
  %26 = getelementptr inbounds [4 x %struct.Slot], ptr %11, i64 0, i64 %25
  call fastcc void @set(ptr noundef nonnull %26, ptr noundef nonnull %5)
  %27 = getelementptr inbounds [4 x %struct.Slot], ptr %12, i64 0, i64 %25
  call fastcc void @set(ptr noundef nonnull %27, ptr noundef nonnull %6)
  %28 = load i32, ptr getelementptr inbounds ([4 x i32], ptr @at, i64 0, i64 1), align 4, !tbaa !9
  %29 = add nsw i32 %28, 1
  %30 = sext i32 %29 to i64
  %31 = getelementptr inbounds [4 x %struct.Slot], ptr %11, i64 0, i64 %30
  call fastcc void @set(ptr noundef nonnull %31, ptr noundef nonnull %5)
  %32 = getelementptr inbounds [4 x %struct.Slot], ptr %12, i64 0, i64 %30
  call fastcc void @set(ptr noundef nonnull %32, ptr noundef nonnull %6)
  %33 = load i32, ptr @enzyme_dup, align 4, !tbaa !9
  %34 = load i32, ptr @enzyme_const, align 4, !tbaa !9
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @run, i32 noundef %33, ptr noundef nonnull %9, ptr noundef nonnull %10, i32 noundef %33, ptr noundef nonnull %11, ptr noundef nonnull %12, i32 noundef %34, ptr noundef nonnull @at, i32 noundef %34, i32 noundef 2, i32 noundef %33, ptr noundef nonnull %7, ptr noundef nonnull %8) #8
  %35 = load double, ptr %3, align 16, !tbaa !5
  %36 = fcmp une double %35, 1.040000e+02
  %37 = getelementptr inbounds [2 x double], ptr %3, i64 0, i64 1
  %38 = load double, ptr %37, align 8
  %39 = fcmp une double %38, 5.200000e+01
  %40 = select i1 %36, i1 true, i1 %39
  %41 = load double, ptr %4, align 16
  %42 = fcmp une double %41, 4.160000e+02
  %43 = select i1 %40, i1 true, i1 %42
  %44 = getelementptr inbounds [2 x double], ptr %4, i64 0, i64 1
  %45 = load double, ptr %44, align 8
  %46 = fcmp une double %45, 3.120000e+02
  %47 = select i1 %43, i1 true, i1 %46
  %48 = zext i1 %47 to i32
  call void @llvm.lifetime.end.p0(i64 128, ptr nonnull %12) #8
  call void @llvm.lifetime.end.p0(i64 128, ptr nonnull %11) #8
  call void @llvm.lifetime.end.p0(i64 96, ptr nonnull %10) #8
  call void @llvm.lifetime.end.p0(i64 96, ptr nonnull %9) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #8
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %6) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %5) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %4) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %3) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %2) #8
  call void @llvm.lifetime.end.p0(i64 16, ptr nonnull %1) #8
  ret i32 %48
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

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr #5

define internal void @run(ptr noalias nocapture noundef readonly %0, ptr noalias nocapture noundef %1, ptr noalias nocapture noundef readonly %2, i32 noundef %3, ptr noalias nocapture noundef writeonly %4) #6 {
  %6 = getelementptr %struct.Slot, ptr %1, i64 1, i32 1
  %7 = getelementptr %struct.Slot, ptr %0, i64 1, i32 1
  %8 = icmp sgt i32 %3, 0
  br i1 %8, label %9, label %26

9:                                                ; preds = %5
  %10 = zext i32 %3 to i64
  br label %14

11:                                               ; preds = %14
  br i1 %8, label %12, label %26

12:                                               ; preds = %11
  %13 = zext i32 %3 to i64
  br label %30

14:                                               ; preds = %9, %14
  %15 = phi i64 [ 0, %9 ], [ %24, %14 ]
  %16 = getelementptr inbounds i32, ptr %2, i64 %15
  %17 = load i32, ptr %16, align 4, !tbaa !9
  %18 = sext i32 %17 to i64
  %19 = getelementptr %struct.Slot, ptr %6, i64 %18
  %20 = getelementptr i32, ptr %16, i64 2
  %21 = load i32, ptr %20, align 4, !tbaa !9
  %22 = sext i32 %21 to i64
  %23 = getelementptr %struct.Slot, ptr %7, i64 %22
  tail call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 8 dereferenceable(16) %19, ptr noundef nonnull align 8 dereferenceable(16) %23, i64 16, i1 false), !tbaa.struct !17
  %24 = add nuw nsw i64 %15, 1
  %25 = icmp eq i64 %24, %10
  br i1 %25, label %11, label %14, !llvm.loop !20

26:                                               ; preds = %30, %5, %11
  %27 = phi double [ 0.000000e+00, %11 ], [ 0.000000e+00, %5 ], [ %45, %30 ]
  store double %27, ptr %6, align 8, !tbaa !5
  %28 = getelementptr inbounds %struct.Slot, ptr %1, i64 1, i32 1, i32 1
  store i64 0, ptr %28, align 8, !tbaa !13
  %29 = fmul double %27, %27
  store double %29, ptr %4, align 8, !tbaa !5
  ret void

30:                                               ; preds = %12, %30
  %31 = phi i64 [ 0, %12 ], [ %42, %30 ]
  %32 = phi double [ 0.000000e+00, %12 ], [ %45, %30 ]
  %33 = getelementptr inbounds i32, ptr %2, i64 %31
  %34 = load i32, ptr %33, align 4, !tbaa !9
  %35 = sext i32 %34 to i64
  %36 = getelementptr %struct.Slot, ptr %6, i64 %35
  %37 = load ptr, ptr %36, align 8, !tbaa !11
  %38 = load double, ptr %37, align 8, !tbaa !5
  %39 = getelementptr inbounds double, ptr %37, i64 1
  %40 = load double, ptr %39, align 8, !tbaa !5
  %41 = fmul double %38, %40
  %42 = add nuw nsw i64 %31, 1
  %43 = trunc i64 %42 to i32
  %44 = sitofp i32 %43 to double
  %45 = tail call double @llvm.fmuladd.f64(double %41, double %44, double %32)
  %46 = icmp eq i64 %42, %13
  br i1 %46, label %26, label %30, !llvm.loop !23
}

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
