; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %t -passes="default<O2>" -S -o %t.opt && %lli %t.opt; fi

; Copies of a length known only at run time that transfer an array of structs
; and other data behind them: numbers, or pointers to numbers. The structs of
; the array must not be taken for the layout of what lies behind it, however the
; program gets there, or if it does not at all. The exit code tells the function.
; Made from this C program with clang -O2 -fno-vectorize -fno-slp-vectorize
; -fno-unroll-loops:
;
;   void* memcpy(void*, const void*, unsigned long);
;   extern int enzyme_dup, enzyme_const; void __enzyme_autodiff(void*, ...);
;   #define NI __attribute__((noinline)) static
;   #define R restrict
;   struct Num { double x; long id; }; struct Tag { double x; const long* id; }; struct Key { long id; double x; };
;   /* The numbers behind the records are only copied. */
;   NI void through(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); struct Num* e = (struct Num*)a; for (long k = 0; k < m; k++) e[k].x = e[k].x * e[k].id; *o = 0; }
;   /* A loop that counts down. */
;   NI void down(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id;
;     const double* v = (const double*)(e + m); for (long j = 2 * (n - m) - 1; j >= 0; j--) s += v[j] * v[j]; *o = s; }
;   /* They start at a place that only the run knows. */
;   NI void place(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id;
;     const double* v = (const double*)(a + e[0].id[1]); for (long j = 0; j < 4; j++) s += v[j] * v[j]; *o = s; }
;   /* A copy of a fixed length takes them out, or one of a length known only at run time. */
;   NI void fixed(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Num* e = (struct Num*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * e[k].id;
;     double v[2][2]; memcpy(v, e + m, sizeof v); for (long i = 0; i < 2; i++) for (long j = 0; j < 2; j++) s += v[i][m > 9] * 0 + v[i][j] * v[i][j]; *o = s; }
;   NI void counted(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id;
;     memcpy(y, e + m, (n - m) * 16); for (long j = 0; j < 4; j++) s += y[j] * y[j]; *o = s; }
;   /* Another function gives the place where they start, or walks through them. */
;   NI const double* behind(const struct Tag* e, long m) { return (const double*)(e + m); }
;   NI void given(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id;
;     const double* v = behind(e, m); for (long j = 0; j < 4; j++) s += v[j] * v[j]; *o = s; }
;   NI double walk(const double* v, const double* end) { double s = 0; for (; v != end; v++) s += *v * *v; return s; }
;   NI void walked(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)a; double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id;
;     const double* v = (const double*)(e + m); *o = s + walk(v, v + 4); }
;   /* The records come behind one number, at a place that only the run knows. */
;   NI void late(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Tag* e = (struct Tag*)(a + m * 4); double s = 0; for (long k = 0; k < m; k++) s += e[k].x * *e[k].id; *o = s * *(double*)a; }
;   /* The numbers of the records only decide what happens with those that the pointers behind them lead to. */
;   NI void table(char* R a, const char* R b, double* R y, long n, long m, double* R o) { memcpy(a, b, n * 16); const struct Key* e = (struct Key*)a; long c = 0; for (long k = 0; k < m; k++) c += e[k].x > 3 ? e[k].id : 0; double s = 0;
;     double* const* p = (double* const*)(e + m); for (long j = 2 * (n - m) - 1; j >= 0; j--) s += *p[j] * *p[j]; *o = c ? s : 0; }
;   NI int wrong(double got, double want) { return got != want; }
;   static const long ids[3] = {5, 32, 7};
;   #define AD(f) __enzyme_autodiff((void*)f, enzyme_dup, a, da, enzyme_dup, b, db, enzyme_dup, y, dy, enzyme_const, 4L, enzyme_const, 2L, enzyme_dup, &o, &d)
;   #define NEW double a[8] = {0}, b[8] = {0}, da[8] = {0}, db[8] = {0}, y[4] = {0}, dy[4] = {0}, o = 0, d = 1; for (int j = 0; j < 4; j++) b[4 + j] = j + 1;
;   #define NUMS(f, code) { NEW struct Num* e = (struct Num*)b; e[0].x = e[1].x = 1; e[0].id = 5; e[1].id = 7; AD(f); if (wrong(db[0], 5) || wrong(db[2], 7)) return code; for (int j = 0; j < 4; j++) if (wrong(db[4 + j], 2 * j + 2)) return code; }
;   #define TAGS(f, code) { NEW struct Tag *e = (struct Tag*)b, *de = (struct Tag*)db; e[0].x = e[1].x = 1; e[0].id = de[0].id = ids; e[1].id = de[1].id = ids + 2; AD(f); if (wrong(db[0], 5) || wrong(db[2], 7)) return code; for (int j = 0; j < 4; j++) if (wrong(db[4 + j], 2 * j + 2)) return code; }
;   int main(void) {
;     { NEW struct Num* e = (struct Num*)b; e[0].x = e[1].x = 1; e[0].id = 5; e[1].id = 7; for (int j = 4; j < 8; j++) da[j] = j; da[0] = da[2] = 1; AD(through); if (wrong(db[0], 5) || wrong(db[2], 7)) return 1; for (int j = 4; j < 8; j++) if (wrong(db[j], j)) return 1; }
;     TAGS(down, 2) TAGS(place, 3) NUMS(fixed, 4) TAGS(counted, 5) TAGS(given, 6) TAGS(walked, 7)
;     { NEW b[0] = 2; struct Tag *e = (struct Tag*)(b + 1), *de = (struct Tag*)(db + 1); e[0].x = e[1].x = 1; e[0].id = de[0].id = ids; e[1].id = de[1].id = ids + 2; AD(late); if (wrong(db[0], 12) || wrong(db[1], 10) || wrong(db[3], 14)) return 8; }
;     { NEW double x[4] = {1, 2, 3, 4}, dx[4] = {0}, none[4] = {0}; struct Key* e = (struct Key*)b; e[0].id = e[1].id = 1; e[0].x = e[1].x = 5; for (int j = 0; j < 4; j++) { ((double**)b)[4 + j] = x + j; ((double**)db)[4 + j] = dx + j; ((double**)da)[4 + j] = none + j; }
;       AD(table); for (int j = 0; j < 4; j++) if (wrong(dx[j], 2 * j + 2)) return 9; }
;     return 0; }

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

%struct.Num = type { double, i64 }
%struct.Tag = type { double, ptr }
%struct.Key = type { i64, double }

@enzyme_dup = external local_unnamed_addr global i32, align 4
@enzyme_const = external local_unnamed_addr global i32, align 4
@ids = internal constant [3 x i64] [i64 5, i64 32, i64 7], align 16
@__const.main.x = private unnamed_addr constant [4 x double] [double 1.000000e+00, double 2.000000e+00, double 3.000000e+00, double 4.000000e+00], align 16

define dso_local noundef i32 @main() local_unnamed_addr #0 {
  %1 = alloca [8 x double], align 16
  %2 = alloca [8 x double], align 16
  %3 = alloca [8 x double], align 16
  %4 = alloca [8 x double], align 16
  %5 = alloca [4 x double], align 16
  %6 = alloca [4 x double], align 16
  %7 = alloca double, align 8
  %8 = alloca double, align 8
  %9 = alloca [8 x double], align 16
  %10 = alloca [8 x double], align 16
  %11 = alloca [8 x double], align 16
  %12 = alloca [8 x double], align 16
  %13 = alloca [4 x double], align 16
  %14 = alloca [4 x double], align 16
  %15 = alloca double, align 8
  %16 = alloca double, align 8
  %17 = alloca [8 x double], align 16
  %18 = alloca [8 x double], align 16
  %19 = alloca [8 x double], align 16
  %20 = alloca [8 x double], align 16
  %21 = alloca [4 x double], align 16
  %22 = alloca [4 x double], align 16
  %23 = alloca double, align 8
  %24 = alloca double, align 8
  %25 = alloca [8 x double], align 16
  %26 = alloca [8 x double], align 16
  %27 = alloca [8 x double], align 16
  %28 = alloca [8 x double], align 16
  %29 = alloca [4 x double], align 16
  %30 = alloca [4 x double], align 16
  %31 = alloca double, align 8
  %32 = alloca double, align 8
  %33 = alloca [8 x double], align 16
  %34 = alloca [8 x double], align 16
  %35 = alloca [8 x double], align 16
  %36 = alloca [8 x double], align 16
  %37 = alloca [4 x double], align 16
  %38 = alloca [4 x double], align 16
  %39 = alloca double, align 8
  %40 = alloca double, align 8
  %41 = alloca [8 x double], align 16
  %42 = alloca [8 x double], align 16
  %43 = alloca [8 x double], align 16
  %44 = alloca [8 x double], align 16
  %45 = alloca [4 x double], align 16
  %46 = alloca [4 x double], align 16
  %47 = alloca double, align 8
  %48 = alloca double, align 8
  %49 = alloca [8 x double], align 16
  %50 = alloca [8 x double], align 16
  %51 = alloca [8 x double], align 16
  %52 = alloca [8 x double], align 16
  %53 = alloca [4 x double], align 16
  %54 = alloca [4 x double], align 16
  %55 = alloca double, align 8
  %56 = alloca double, align 8
  %57 = alloca [8 x double], align 16
  %58 = alloca [8 x double], align 16
  %59 = alloca [8 x double], align 16
  %60 = alloca [8 x double], align 16
  %61 = alloca [4 x double], align 16
  %62 = alloca [4 x double], align 16
  %63 = alloca double, align 8
  %64 = alloca double, align 8
  %65 = alloca [8 x double], align 16
  %66 = alloca [8 x double], align 16
  %67 = alloca [8 x double], align 16
  %68 = alloca [8 x double], align 16
  %69 = alloca [4 x double], align 16
  %70 = alloca [4 x double], align 16
  %71 = alloca double, align 8
  %72 = alloca double, align 8
  %73 = alloca [4 x double], align 16
  %74 = alloca [4 x double], align 16
  %75 = alloca [4 x double], align 16
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %1) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %1, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %2) #10
  %76 = getelementptr inbounds i8, ptr %2, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %76, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %3) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %3, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %4) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %4, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %5) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %5, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %6) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %6, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %7) #10
  store double 0.000000e+00, ptr %7, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %8) #10
  store double 1.000000e+00, ptr %8, align 8, !tbaa !5
  br label %81

77:                                               ; preds = %81
  %78 = getelementptr inbounds %struct.Num, ptr %2, i64 1
  store double 1.000000e+00, ptr %78, align 16, !tbaa !9
  store double 1.000000e+00, ptr %2, align 16, !tbaa !9
  %79 = getelementptr inbounds %struct.Num, ptr %2, i64 0, i32 1
  store i64 5, ptr %79, align 8, !tbaa !12
  %80 = getelementptr inbounds %struct.Num, ptr %2, i64 1, i32 1
  store i64 7, ptr %80, align 8, !tbaa !12
  br label %96

81:                                               ; preds = %0, %81
  %82 = phi i64 [ 0, %0 ], [ %83, %81 ]
  %83 = add nuw nsw i64 %82, 1
  %84 = trunc i64 %83 to i32
  %85 = sitofp i32 %84 to double
  %86 = or i64 %82, 4
  %87 = getelementptr inbounds [8 x double], ptr %2, i64 0, i64 %86
  store double %85, ptr %87, align 8, !tbaa !5
  %88 = icmp eq i64 %83, 4
  br i1 %88, label %77, label %81, !llvm.loop !13

89:                                               ; preds = %96
  %90 = getelementptr inbounds [8 x double], ptr %3, i64 0, i64 2
  store double 1.000000e+00, ptr %90, align 16, !tbaa !5
  store double 1.000000e+00, ptr %3, align 16, !tbaa !5
  %91 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %92 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @through, i32 noundef %91, ptr noundef nonnull %1, ptr noundef nonnull %3, i32 noundef %91, ptr noundef nonnull %2, ptr noundef nonnull %4, i32 noundef %91, ptr noundef nonnull %5, ptr noundef nonnull %6, i32 noundef %92, i64 noundef 4, i32 noundef %92, i64 noundef 2, i32 noundef %91, ptr noundef nonnull %7, ptr noundef nonnull %8) #10
  %93 = load double, ptr %4, align 16, !tbaa !5
  %94 = call fastcc i32 @wrong(double noundef %93, double noundef 5.000000e+00), !range !18
  %95 = icmp eq i32 %94, 0
  br i1 %95, label %103, label %119

96:                                               ; preds = %77, %96
  %97 = phi i64 [ 4, %77 ], [ %101, %96 ]
  %98 = trunc i64 %97 to i32
  %99 = sitofp i32 %98 to double
  %100 = getelementptr inbounds [8 x double], ptr %3, i64 0, i64 %97
  store double %99, ptr %100, align 8, !tbaa !5
  %101 = add nuw nsw i64 %97, 1
  %102 = icmp eq i64 %101, 8
  br i1 %102, label %89, label %96, !llvm.loop !19

103:                                              ; preds = %89
  %104 = getelementptr inbounds [8 x double], ptr %4, i64 0, i64 2
  %105 = load double, ptr %104, align 16, !tbaa !5
  %106 = call fastcc i32 @wrong(double noundef %105, double noundef 7.000000e+00), !range !18
  %107 = icmp eq i32 %106, 0
  br i1 %107, label %111, label %119

108:                                              ; preds = %111
  %109 = add nuw nsw i64 %112, 1
  %110 = icmp eq i64 %109, 8
  br i1 %110, label %120, label %111, !llvm.loop !20

111:                                              ; preds = %103, %108
  %112 = phi i64 [ %109, %108 ], [ 4, %103 ]
  %113 = getelementptr inbounds [8 x double], ptr %4, i64 0, i64 %112
  %114 = load double, ptr %113, align 8, !tbaa !5
  %115 = trunc i64 %112 to i32
  %116 = sitofp i32 %115 to double
  %117 = call fastcc i32 @wrong(double noundef %114, double noundef %116), !range !18
  %118 = icmp eq i32 %117, 0
  br i1 %118, label %108, label %119

119:                                              ; preds = %111, %103, %89
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %6) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %5) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %4) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %3) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %2) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %1) #10
  br label %440

120:                                              ; preds = %108
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %8) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %7) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %6) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %5) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %4) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %3) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %2) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %1) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %9) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %9, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %10) #10
  %121 = getelementptr inbounds i8, ptr %10, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %121, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %11) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %11, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %12) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %12, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %13) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %13, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %14) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %14, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %15) #10
  store double 0.000000e+00, ptr %15, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %16) #10
  store double 1.000000e+00, ptr %16, align 8, !tbaa !5
  br label %133

122:                                              ; preds = %133
  %123 = getelementptr inbounds %struct.Tag, ptr %10, i64 1
  store double 1.000000e+00, ptr %123, align 16, !tbaa !21
  store double 1.000000e+00, ptr %10, align 16, !tbaa !21
  %124 = getelementptr inbounds %struct.Tag, ptr %12, i64 0, i32 1
  store ptr @ids, ptr %124, align 8, !tbaa !24
  %125 = getelementptr inbounds %struct.Tag, ptr %10, i64 0, i32 1
  store ptr @ids, ptr %125, align 8, !tbaa !24
  %126 = getelementptr inbounds %struct.Tag, ptr %12, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %126, align 8, !tbaa !24
  %127 = getelementptr inbounds %struct.Tag, ptr %10, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %127, align 8, !tbaa !24
  %128 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %129 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @down, i32 noundef %128, ptr noundef nonnull %9, ptr noundef nonnull %11, i32 noundef %128, ptr noundef nonnull %10, ptr noundef nonnull %12, i32 noundef %128, ptr noundef nonnull %13, ptr noundef nonnull %14, i32 noundef %129, i64 noundef 4, i32 noundef %129, i64 noundef 2, i32 noundef %128, ptr noundef nonnull %15, ptr noundef nonnull %16) #10
  %130 = load double, ptr %12, align 16, !tbaa !5
  %131 = call fastcc i32 @wrong(double noundef %130, double noundef 5.000000e+00), !range !18
  %132 = icmp eq i32 %131, 0
  br i1 %132, label %141, label %160

133:                                              ; preds = %120, %133
  %134 = phi i64 [ 0, %120 ], [ %135, %133 ]
  %135 = add nuw nsw i64 %134, 1
  %136 = trunc i64 %135 to i32
  %137 = sitofp i32 %136 to double
  %138 = or i64 %134, 4
  %139 = getelementptr inbounds [8 x double], ptr %10, i64 0, i64 %138
  store double %137, ptr %139, align 8, !tbaa !5
  %140 = icmp eq i64 %135, 4
  br i1 %140, label %122, label %133, !llvm.loop !25

141:                                              ; preds = %122
  %142 = getelementptr inbounds %struct.Tag, ptr %12, i64 1
  %143 = load double, ptr %142, align 16, !tbaa !5
  %144 = call fastcc i32 @wrong(double noundef %143, double noundef 7.000000e+00), !range !18
  %145 = icmp eq i32 %144, 0
  br i1 %145, label %149, label %160

146:                                              ; preds = %149
  %147 = add nuw nsw i64 %150, 1
  %148 = icmp eq i64 %147, 4
  br i1 %148, label %161, label %149, !llvm.loop !26

149:                                              ; preds = %141, %146
  %150 = phi i64 [ %147, %146 ], [ 0, %141 ]
  %151 = or i64 %150, 4
  %152 = getelementptr inbounds [8 x double], ptr %12, i64 0, i64 %151
  %153 = load double, ptr %152, align 8, !tbaa !5
  %154 = trunc i64 %150 to i32
  %155 = shl i32 %154, 1
  %156 = add i32 %155, 2
  %157 = sitofp i32 %156 to double
  %158 = call fastcc i32 @wrong(double noundef %153, double noundef %157), !range !18
  %159 = icmp eq i32 %158, 0
  br i1 %159, label %146, label %160

160:                                              ; preds = %149, %141, %122
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %14) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %13) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %12) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %11) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %10) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %9) #10
  br label %440

161:                                              ; preds = %146
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %16) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %15) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %14) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %13) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %12) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %11) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %10) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %9) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %17) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %17, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %18) #10
  %162 = getelementptr inbounds i8, ptr %18, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %162, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %19) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %19, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %20) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %20, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %21) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %21, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %22) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %22, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %23) #10
  store double 0.000000e+00, ptr %23, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %24) #10
  store double 1.000000e+00, ptr %24, align 8, !tbaa !5
  br label %174

163:                                              ; preds = %174
  %164 = getelementptr inbounds %struct.Tag, ptr %18, i64 1
  store double 1.000000e+00, ptr %164, align 16, !tbaa !21
  store double 1.000000e+00, ptr %18, align 16, !tbaa !21
  %165 = getelementptr inbounds %struct.Tag, ptr %20, i64 0, i32 1
  store ptr @ids, ptr %165, align 8, !tbaa !24
  %166 = getelementptr inbounds %struct.Tag, ptr %18, i64 0, i32 1
  store ptr @ids, ptr %166, align 8, !tbaa !24
  %167 = getelementptr inbounds %struct.Tag, ptr %20, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %167, align 8, !tbaa !24
  %168 = getelementptr inbounds %struct.Tag, ptr %18, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %168, align 8, !tbaa !24
  %169 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %170 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @place, i32 noundef %169, ptr noundef nonnull %17, ptr noundef nonnull %19, i32 noundef %169, ptr noundef nonnull %18, ptr noundef nonnull %20, i32 noundef %169, ptr noundef nonnull %21, ptr noundef nonnull %22, i32 noundef %170, i64 noundef 4, i32 noundef %170, i64 noundef 2, i32 noundef %169, ptr noundef nonnull %23, ptr noundef nonnull %24) #10
  %171 = load double, ptr %20, align 16, !tbaa !5
  %172 = call fastcc i32 @wrong(double noundef %171, double noundef 5.000000e+00), !range !18
  %173 = icmp eq i32 %172, 0
  br i1 %173, label %182, label %201

174:                                              ; preds = %161, %174
  %175 = phi i64 [ 0, %161 ], [ %176, %174 ]
  %176 = add nuw nsw i64 %175, 1
  %177 = trunc i64 %176 to i32
  %178 = sitofp i32 %177 to double
  %179 = or i64 %175, 4
  %180 = getelementptr inbounds [8 x double], ptr %18, i64 0, i64 %179
  store double %178, ptr %180, align 8, !tbaa !5
  %181 = icmp eq i64 %176, 4
  br i1 %181, label %163, label %174, !llvm.loop !27

182:                                              ; preds = %163
  %183 = getelementptr inbounds %struct.Tag, ptr %20, i64 1
  %184 = load double, ptr %183, align 16, !tbaa !5
  %185 = call fastcc i32 @wrong(double noundef %184, double noundef 7.000000e+00), !range !18
  %186 = icmp eq i32 %185, 0
  br i1 %186, label %190, label %201

187:                                              ; preds = %190
  %188 = add nuw nsw i64 %191, 1
  %189 = icmp eq i64 %188, 4
  br i1 %189, label %202, label %190, !llvm.loop !28

190:                                              ; preds = %182, %187
  %191 = phi i64 [ %188, %187 ], [ 0, %182 ]
  %192 = or i64 %191, 4
  %193 = getelementptr inbounds [8 x double], ptr %20, i64 0, i64 %192
  %194 = load double, ptr %193, align 8, !tbaa !5
  %195 = trunc i64 %191 to i32
  %196 = shl i32 %195, 1
  %197 = add i32 %196, 2
  %198 = sitofp i32 %197 to double
  %199 = call fastcc i32 @wrong(double noundef %194, double noundef %198), !range !18
  %200 = icmp eq i32 %199, 0
  br i1 %200, label %187, label %201

201:                                              ; preds = %190, %182, %163
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %22) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %21) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %20) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %19) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %18) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %17) #10
  br label %440

202:                                              ; preds = %187
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %24) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %23) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %22) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %21) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %20) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %19) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %18) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %17) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %25) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %25, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %26) #10
  %203 = getelementptr inbounds i8, ptr %26, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %203, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %27) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %27, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %28) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %28, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %29) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %29, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %30) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %30, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %31) #10
  store double 0.000000e+00, ptr %31, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %32) #10
  store double 1.000000e+00, ptr %32, align 8, !tbaa !5
  br label %213

204:                                              ; preds = %213
  %205 = getelementptr inbounds %struct.Num, ptr %26, i64 1
  store double 1.000000e+00, ptr %205, align 16, !tbaa !9
  store double 1.000000e+00, ptr %26, align 16, !tbaa !9
  %206 = getelementptr inbounds %struct.Num, ptr %26, i64 0, i32 1
  store i64 5, ptr %206, align 8, !tbaa !12
  %207 = getelementptr inbounds %struct.Num, ptr %26, i64 1, i32 1
  store i64 7, ptr %207, align 8, !tbaa !12
  %208 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %209 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @fixed, i32 noundef %208, ptr noundef nonnull %25, ptr noundef nonnull %27, i32 noundef %208, ptr noundef nonnull %26, ptr noundef nonnull %28, i32 noundef %208, ptr noundef nonnull %29, ptr noundef nonnull %30, i32 noundef %209, i64 noundef 4, i32 noundef %209, i64 noundef 2, i32 noundef %208, ptr noundef nonnull %31, ptr noundef nonnull %32) #10
  %210 = load double, ptr %28, align 16, !tbaa !5
  %211 = call fastcc i32 @wrong(double noundef %210, double noundef 5.000000e+00), !range !18
  %212 = icmp eq i32 %211, 0
  br i1 %212, label %221, label %240

213:                                              ; preds = %202, %213
  %214 = phi i64 [ 0, %202 ], [ %215, %213 ]
  %215 = add nuw nsw i64 %214, 1
  %216 = trunc i64 %215 to i32
  %217 = sitofp i32 %216 to double
  %218 = or i64 %214, 4
  %219 = getelementptr inbounds [8 x double], ptr %26, i64 0, i64 %218
  store double %217, ptr %219, align 8, !tbaa !5
  %220 = icmp eq i64 %215, 4
  br i1 %220, label %204, label %213, !llvm.loop !29

221:                                              ; preds = %204
  %222 = getelementptr inbounds [8 x double], ptr %28, i64 0, i64 2
  %223 = load double, ptr %222, align 16, !tbaa !5
  %224 = call fastcc i32 @wrong(double noundef %223, double noundef 7.000000e+00), !range !18
  %225 = icmp eq i32 %224, 0
  br i1 %225, label %229, label %240

226:                                              ; preds = %229
  %227 = add nuw nsw i64 %230, 1
  %228 = icmp eq i64 %227, 4
  br i1 %228, label %241, label %229, !llvm.loop !30

229:                                              ; preds = %221, %226
  %230 = phi i64 [ %227, %226 ], [ 0, %221 ]
  %231 = or i64 %230, 4
  %232 = getelementptr inbounds [8 x double], ptr %28, i64 0, i64 %231
  %233 = load double, ptr %232, align 8, !tbaa !5
  %234 = trunc i64 %230 to i32
  %235 = shl i32 %234, 1
  %236 = add i32 %235, 2
  %237 = sitofp i32 %236 to double
  %238 = call fastcc i32 @wrong(double noundef %233, double noundef %237), !range !18
  %239 = icmp eq i32 %238, 0
  br i1 %239, label %226, label %240

240:                                              ; preds = %229, %221, %204
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %32) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %31) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %30) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %29) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %28) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %27) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %26) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %25) #10
  br label %440

241:                                              ; preds = %226
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %32) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %31) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %30) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %29) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %28) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %27) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %26) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %25) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %33) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %33, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %34) #10
  %242 = getelementptr inbounds i8, ptr %34, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %242, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %35) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %35, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %36) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %36, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %37) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %37, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %38) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %38, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %39) #10
  store double 0.000000e+00, ptr %39, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %40) #10
  store double 1.000000e+00, ptr %40, align 8, !tbaa !5
  br label %254

243:                                              ; preds = %254
  %244 = getelementptr inbounds %struct.Tag, ptr %34, i64 1
  store double 1.000000e+00, ptr %244, align 16, !tbaa !21
  store double 1.000000e+00, ptr %34, align 16, !tbaa !21
  %245 = getelementptr inbounds %struct.Tag, ptr %36, i64 0, i32 1
  store ptr @ids, ptr %245, align 8, !tbaa !24
  %246 = getelementptr inbounds %struct.Tag, ptr %34, i64 0, i32 1
  store ptr @ids, ptr %246, align 8, !tbaa !24
  %247 = getelementptr inbounds %struct.Tag, ptr %36, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %247, align 8, !tbaa !24
  %248 = getelementptr inbounds %struct.Tag, ptr %34, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %248, align 8, !tbaa !24
  %249 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %250 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @counted, i32 noundef %249, ptr noundef nonnull %33, ptr noundef nonnull %35, i32 noundef %249, ptr noundef nonnull %34, ptr noundef nonnull %36, i32 noundef %249, ptr noundef nonnull %37, ptr noundef nonnull %38, i32 noundef %250, i64 noundef 4, i32 noundef %250, i64 noundef 2, i32 noundef %249, ptr noundef nonnull %39, ptr noundef nonnull %40) #10
  %251 = load double, ptr %36, align 16, !tbaa !5
  %252 = call fastcc i32 @wrong(double noundef %251, double noundef 5.000000e+00), !range !18
  %253 = icmp eq i32 %252, 0
  br i1 %253, label %262, label %281

254:                                              ; preds = %241, %254
  %255 = phi i64 [ 0, %241 ], [ %256, %254 ]
  %256 = add nuw nsw i64 %255, 1
  %257 = trunc i64 %256 to i32
  %258 = sitofp i32 %257 to double
  %259 = or i64 %255, 4
  %260 = getelementptr inbounds [8 x double], ptr %34, i64 0, i64 %259
  store double %258, ptr %260, align 8, !tbaa !5
  %261 = icmp eq i64 %256, 4
  br i1 %261, label %243, label %254, !llvm.loop !31

262:                                              ; preds = %243
  %263 = getelementptr inbounds %struct.Tag, ptr %36, i64 1
  %264 = load double, ptr %263, align 16, !tbaa !5
  %265 = call fastcc i32 @wrong(double noundef %264, double noundef 7.000000e+00), !range !18
  %266 = icmp eq i32 %265, 0
  br i1 %266, label %270, label %281

267:                                              ; preds = %270
  %268 = add nuw nsw i64 %271, 1
  %269 = icmp eq i64 %268, 4
  br i1 %269, label %282, label %270, !llvm.loop !32

270:                                              ; preds = %262, %267
  %271 = phi i64 [ %268, %267 ], [ 0, %262 ]
  %272 = or i64 %271, 4
  %273 = getelementptr inbounds [8 x double], ptr %36, i64 0, i64 %272
  %274 = load double, ptr %273, align 8, !tbaa !5
  %275 = trunc i64 %271 to i32
  %276 = shl i32 %275, 1
  %277 = add i32 %276, 2
  %278 = sitofp i32 %277 to double
  %279 = call fastcc i32 @wrong(double noundef %274, double noundef %278), !range !18
  %280 = icmp eq i32 %279, 0
  br i1 %280, label %267, label %281

281:                                              ; preds = %270, %262, %243
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %40) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %39) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %38) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %37) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %36) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %35) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %34) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %33) #10
  br label %440

282:                                              ; preds = %267
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %40) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %39) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %38) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %37) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %36) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %35) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %34) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %33) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %41) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %41, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %42) #10
  %283 = getelementptr inbounds i8, ptr %42, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %283, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %43) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %43, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %44) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %44, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %45) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %45, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %46) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %46, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %47) #10
  store double 0.000000e+00, ptr %47, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %48) #10
  store double 1.000000e+00, ptr %48, align 8, !tbaa !5
  br label %295

284:                                              ; preds = %295
  %285 = getelementptr inbounds %struct.Tag, ptr %42, i64 1
  store double 1.000000e+00, ptr %285, align 16, !tbaa !21
  store double 1.000000e+00, ptr %42, align 16, !tbaa !21
  %286 = getelementptr inbounds %struct.Tag, ptr %44, i64 0, i32 1
  store ptr @ids, ptr %286, align 8, !tbaa !24
  %287 = getelementptr inbounds %struct.Tag, ptr %42, i64 0, i32 1
  store ptr @ids, ptr %287, align 8, !tbaa !24
  %288 = getelementptr inbounds %struct.Tag, ptr %44, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %288, align 8, !tbaa !24
  %289 = getelementptr inbounds %struct.Tag, ptr %42, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %289, align 8, !tbaa !24
  %290 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %291 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @given, i32 noundef %290, ptr noundef nonnull %41, ptr noundef nonnull %43, i32 noundef %290, ptr noundef nonnull %42, ptr noundef nonnull %44, i32 noundef %290, ptr noundef nonnull %45, ptr noundef nonnull %46, i32 noundef %291, i64 noundef 4, i32 noundef %291, i64 noundef 2, i32 noundef %290, ptr noundef nonnull %47, ptr noundef nonnull %48) #10
  %292 = load double, ptr %44, align 16, !tbaa !5
  %293 = call fastcc i32 @wrong(double noundef %292, double noundef 5.000000e+00), !range !18
  %294 = icmp eq i32 %293, 0
  br i1 %294, label %303, label %322

295:                                              ; preds = %282, %295
  %296 = phi i64 [ 0, %282 ], [ %297, %295 ]
  %297 = add nuw nsw i64 %296, 1
  %298 = trunc i64 %297 to i32
  %299 = sitofp i32 %298 to double
  %300 = or i64 %296, 4
  %301 = getelementptr inbounds [8 x double], ptr %42, i64 0, i64 %300
  store double %299, ptr %301, align 8, !tbaa !5
  %302 = icmp eq i64 %297, 4
  br i1 %302, label %284, label %295, !llvm.loop !33

303:                                              ; preds = %284
  %304 = getelementptr inbounds %struct.Tag, ptr %44, i64 1
  %305 = load double, ptr %304, align 16, !tbaa !5
  %306 = call fastcc i32 @wrong(double noundef %305, double noundef 7.000000e+00), !range !18
  %307 = icmp eq i32 %306, 0
  br i1 %307, label %311, label %322

308:                                              ; preds = %311
  %309 = add nuw nsw i64 %312, 1
  %310 = icmp eq i64 %309, 4
  br i1 %310, label %323, label %311, !llvm.loop !34

311:                                              ; preds = %303, %308
  %312 = phi i64 [ %309, %308 ], [ 0, %303 ]
  %313 = or i64 %312, 4
  %314 = getelementptr inbounds [8 x double], ptr %44, i64 0, i64 %313
  %315 = load double, ptr %314, align 8, !tbaa !5
  %316 = trunc i64 %312 to i32
  %317 = shl i32 %316, 1
  %318 = add i32 %317, 2
  %319 = sitofp i32 %318 to double
  %320 = call fastcc i32 @wrong(double noundef %315, double noundef %319), !range !18
  %321 = icmp eq i32 %320, 0
  br i1 %321, label %308, label %322

322:                                              ; preds = %311, %303, %284
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %48) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %47) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %46) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %45) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %44) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %43) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %42) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %41) #10
  br label %440

323:                                              ; preds = %308
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %48) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %47) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %46) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %45) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %44) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %43) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %42) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %41) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %49) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %49, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %50) #10
  %324 = getelementptr inbounds i8, ptr %50, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %324, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %51) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %51, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %52) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %52, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %53) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %53, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %54) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %54, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %55) #10
  store double 0.000000e+00, ptr %55, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %56) #10
  store double 1.000000e+00, ptr %56, align 8, !tbaa !5
  br label %336

325:                                              ; preds = %336
  %326 = getelementptr inbounds %struct.Tag, ptr %50, i64 1
  store double 1.000000e+00, ptr %326, align 16, !tbaa !21
  store double 1.000000e+00, ptr %50, align 16, !tbaa !21
  %327 = getelementptr inbounds %struct.Tag, ptr %52, i64 0, i32 1
  store ptr @ids, ptr %327, align 8, !tbaa !24
  %328 = getelementptr inbounds %struct.Tag, ptr %50, i64 0, i32 1
  store ptr @ids, ptr %328, align 8, !tbaa !24
  %329 = getelementptr inbounds %struct.Tag, ptr %52, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %329, align 8, !tbaa !24
  %330 = getelementptr inbounds %struct.Tag, ptr %50, i64 1, i32 1
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %330, align 8, !tbaa !24
  %331 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %332 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @walked, i32 noundef %331, ptr noundef nonnull %49, ptr noundef nonnull %51, i32 noundef %331, ptr noundef nonnull %50, ptr noundef nonnull %52, i32 noundef %331, ptr noundef nonnull %53, ptr noundef nonnull %54, i32 noundef %332, i64 noundef 4, i32 noundef %332, i64 noundef 2, i32 noundef %331, ptr noundef nonnull %55, ptr noundef nonnull %56) #10
  %333 = load double, ptr %52, align 16, !tbaa !5
  %334 = call fastcc i32 @wrong(double noundef %333, double noundef 5.000000e+00), !range !18
  %335 = icmp eq i32 %334, 0
  br i1 %335, label %344, label %363

336:                                              ; preds = %323, %336
  %337 = phi i64 [ 0, %323 ], [ %338, %336 ]
  %338 = add nuw nsw i64 %337, 1
  %339 = trunc i64 %338 to i32
  %340 = sitofp i32 %339 to double
  %341 = or i64 %337, 4
  %342 = getelementptr inbounds [8 x double], ptr %50, i64 0, i64 %341
  store double %340, ptr %342, align 8, !tbaa !5
  %343 = icmp eq i64 %338, 4
  br i1 %343, label %325, label %336, !llvm.loop !35

344:                                              ; preds = %325
  %345 = getelementptr inbounds %struct.Tag, ptr %52, i64 1
  %346 = load double, ptr %345, align 16, !tbaa !5
  %347 = call fastcc i32 @wrong(double noundef %346, double noundef 7.000000e+00), !range !18
  %348 = icmp eq i32 %347, 0
  br i1 %348, label %352, label %363

349:                                              ; preds = %352
  %350 = add nuw nsw i64 %353, 1
  %351 = icmp eq i64 %350, 4
  br i1 %351, label %364, label %352, !llvm.loop !36

352:                                              ; preds = %344, %349
  %353 = phi i64 [ %350, %349 ], [ 0, %344 ]
  %354 = or i64 %353, 4
  %355 = getelementptr inbounds [8 x double], ptr %52, i64 0, i64 %354
  %356 = load double, ptr %355, align 8, !tbaa !5
  %357 = trunc i64 %353 to i32
  %358 = shl i32 %357, 1
  %359 = add i32 %358, 2
  %360 = sitofp i32 %359 to double
  %361 = call fastcc i32 @wrong(double noundef %356, double noundef %360), !range !18
  %362 = icmp eq i32 %361, 0
  br i1 %362, label %349, label %363

363:                                              ; preds = %352, %344, %325
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %55) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %54) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %53) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %52) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %51) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %50) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %49) #10
  br label %440

364:                                              ; preds = %349
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %56) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %55) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %54) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %53) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %52) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %51) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %50) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %49) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %57) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %57, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %58) #10
  %365 = getelementptr inbounds i8, ptr %58, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %365, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %59) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %59, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %60) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %60, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %61) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %61, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %62) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %62, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %63) #10
  store double 0.000000e+00, ptr %63, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %64) #10
  store double 1.000000e+00, ptr %64, align 8, !tbaa !5
  br label %378

366:                                              ; preds = %378
  store double 2.000000e+00, ptr %58, align 16, !tbaa !5
  %367 = getelementptr inbounds double, ptr %58, i64 1
  %368 = getelementptr inbounds double, ptr %58, i64 3
  store double 1.000000e+00, ptr %368, align 8, !tbaa !21
  store double 1.000000e+00, ptr %367, align 8, !tbaa !21
  %369 = getelementptr inbounds double, ptr %60, i64 2
  store ptr @ids, ptr %369, align 16, !tbaa !24
  %370 = getelementptr inbounds double, ptr %58, i64 2
  store ptr @ids, ptr %370, align 16, !tbaa !24
  %371 = getelementptr inbounds double, ptr %60, i64 4
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %371, align 16, !tbaa !24
  %372 = getelementptr inbounds double, ptr %58, i64 4
  store ptr getelementptr inbounds ([3 x i64], ptr @ids, i64 0, i64 2), ptr %372, align 16, !tbaa !24
  %373 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %374 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @late, i32 noundef %373, ptr noundef nonnull %57, ptr noundef nonnull %59, i32 noundef %373, ptr noundef nonnull %58, ptr noundef nonnull %60, i32 noundef %373, ptr noundef nonnull %61, ptr noundef nonnull %62, i32 noundef %374, i64 noundef 4, i32 noundef %374, i64 noundef 2, i32 noundef %373, ptr noundef nonnull %63, ptr noundef nonnull %64) #10
  %375 = load double, ptr %60, align 16, !tbaa !5
  %376 = call fastcc i32 @wrong(double noundef %375, double noundef 1.200000e+01), !range !18
  %377 = icmp eq i32 %376, 0
  br i1 %377, label %386, label %396

378:                                              ; preds = %364, %378
  %379 = phi i64 [ 0, %364 ], [ %380, %378 ]
  %380 = add nuw nsw i64 %379, 1
  %381 = trunc i64 %380 to i32
  %382 = sitofp i32 %381 to double
  %383 = or i64 %379, 4
  %384 = getelementptr inbounds [8 x double], ptr %58, i64 0, i64 %383
  store double %382, ptr %384, align 8, !tbaa !5
  %385 = icmp eq i64 %380, 4
  br i1 %385, label %366, label %378, !llvm.loop !37

386:                                              ; preds = %366
  %387 = getelementptr inbounds double, ptr %60, i64 1
  %388 = load double, ptr %387, align 8, !tbaa !5
  %389 = call fastcc i32 @wrong(double noundef %388, double noundef 1.000000e+01), !range !18
  %390 = icmp eq i32 %389, 0
  br i1 %390, label %391, label %396

391:                                              ; preds = %386
  %392 = getelementptr inbounds [8 x double], ptr %60, i64 0, i64 3
  %393 = load double, ptr %392, align 8, !tbaa !5
  %394 = call fastcc i32 @wrong(double noundef %393, double noundef 1.400000e+01), !range !18
  %395 = icmp eq i32 %394, 0
  br i1 %395, label %397, label %396

396:                                              ; preds = %386, %366, %391
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %64) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %63) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %62) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %61) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %60) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %59) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %58) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %57) #10
  br label %440

397:                                              ; preds = %391
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %64) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %63) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %62) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %61) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %60) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %59) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %58) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %57) #10
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %65) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %65, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %66) #10
  %398 = getelementptr inbounds i8, ptr %66, i64 32
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %398, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %67) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %67, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 64, ptr nonnull %68) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(64) %68, i8 0, i64 64, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %69) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %69, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %70) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %70, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %71) #10
  store double 0.000000e+00, ptr %71, align 8, !tbaa !5
  call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %72) #10
  store double 1.000000e+00, ptr %72, align 8, !tbaa !5
  br label %403

399:                                              ; preds = %403
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %73) #10
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %73, ptr noundef nonnull align 16 dereferenceable(32) @__const.main.x, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %74) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %74, i8 0, i64 32, i1 false)
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %75) #10
  call void @llvm.memset.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %75, i8 0, i64 32, i1 false)
  %400 = getelementptr inbounds %struct.Key, ptr %66, i64 1
  store i64 1, ptr %400, align 16, !tbaa !38
  store i64 1, ptr %66, align 16, !tbaa !38
  %401 = getelementptr inbounds %struct.Key, ptr %66, i64 1, i32 1
  store double 5.000000e+00, ptr %401, align 8, !tbaa !40
  %402 = getelementptr inbounds %struct.Key, ptr %66, i64 0, i32 1
  store double 5.000000e+00, ptr %402, align 8, !tbaa !40
  br label %414

403:                                              ; preds = %397, %403
  %404 = phi i64 [ 0, %397 ], [ %405, %403 ]
  %405 = add nuw nsw i64 %404, 1
  %406 = trunc i64 %405 to i32
  %407 = sitofp i32 %406 to double
  %408 = or i64 %404, 4
  %409 = getelementptr inbounds [8 x double], ptr %66, i64 0, i64 %408
  store double %407, ptr %409, align 8, !tbaa !5
  %410 = icmp eq i64 %405, 4
  br i1 %410, label %399, label %403, !llvm.loop !41

411:                                              ; preds = %414
  %412 = load i32, ptr @enzyme_dup, align 4, !tbaa !16
  %413 = load i32, ptr @enzyme_const, align 4, !tbaa !16
  call void (ptr, ...) @__enzyme_autodiff(ptr noundef nonnull @table, i32 noundef %412, ptr noundef nonnull %65, ptr noundef nonnull %67, i32 noundef %412, ptr noundef nonnull %66, ptr noundef nonnull %68, i32 noundef %412, ptr noundef nonnull %69, ptr noundef nonnull %70, i32 noundef %413, i64 noundef 4, i32 noundef %413, i64 noundef 2, i32 noundef %412, ptr noundef nonnull %71, ptr noundef nonnull %72) #10
  br label %428

414:                                              ; preds = %399, %414
  %415 = phi i64 [ 0, %399 ], [ %423, %414 ]
  %416 = getelementptr inbounds double, ptr %73, i64 %415
  %417 = or i64 %415, 4
  %418 = getelementptr inbounds ptr, ptr %66, i64 %417
  store ptr %416, ptr %418, align 8, !tbaa !42
  %419 = getelementptr inbounds double, ptr %74, i64 %415
  %420 = getelementptr inbounds ptr, ptr %68, i64 %417
  store ptr %419, ptr %420, align 8, !tbaa !42
  %421 = getelementptr inbounds double, ptr %75, i64 %415
  %422 = getelementptr inbounds ptr, ptr %67, i64 %417
  store ptr %421, ptr %422, align 8, !tbaa !42
  %423 = add nuw nsw i64 %415, 1
  %424 = icmp eq i64 %423, 4
  br i1 %424, label %411, label %414, !llvm.loop !43

425:                                              ; preds = %428
  %426 = add nuw nsw i64 %429, 1
  %427 = icmp eq i64 %426, 4
  br i1 %427, label %438, label %428, !llvm.loop !44

428:                                              ; preds = %411, %425
  %429 = phi i64 [ 0, %411 ], [ %426, %425 ]
  %430 = getelementptr inbounds [4 x double], ptr %74, i64 0, i64 %429
  %431 = load double, ptr %430, align 8, !tbaa !5
  %432 = trunc i64 %429 to i32
  %433 = shl i32 %432, 1
  %434 = add i32 %433, 2
  %435 = sitofp i32 %434 to double
  %436 = call fastcc i32 @wrong(double noundef %431, double noundef %435), !range !18
  %437 = icmp eq i32 %436, 0
  br i1 %437, label %425, label %438

438:                                              ; preds = %428, %425
  %439 = phi i32 [ 0, %425 ], [ 9, %428 ]
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %75) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %74) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %73) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %72) #10
  call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %71) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %70) #10
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %69) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %68) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %67) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %66) #10
  call void @llvm.lifetime.end.p0(i64 64, ptr nonnull %65) #10
  br label %440

440:                                              ; preds = %396, %363, %322, %281, %240, %201, %160, %119, %438
  %441 = phi i32 [ %439, %438 ], [ 1, %119 ], [ 2, %160 ], [ 3, %201 ], [ 4, %240 ], [ 5, %281 ], [ 6, %322 ], [ 7, %363 ], [ 8, %396 ]
  ret i32 %441
}

declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #1

declare void @llvm.memset.p0.i64(ptr nocapture writeonly, i8, i64, i1 immarg) #2

declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #1

declare void @__enzyme_autodiff(ptr noundef, ...) local_unnamed_addr

define internal void @through(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #4 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %10, label %9

9:                                                ; preds = %10, %6
  store double 0.000000e+00, ptr %5, align 8, !tbaa !5
  ret void

10:                                               ; preds = %6, %10
  %11 = phi i64 [ %18, %10 ], [ 0, %6 ]
  %12 = getelementptr inbounds %struct.Num, ptr %0, i64 %11
  %13 = load double, ptr %12, align 8, !tbaa !9
  %14 = getelementptr inbounds %struct.Num, ptr %0, i64 %11, i32 1
  %15 = load i64, ptr %14, align 8, !tbaa !12
  %16 = sitofp i64 %15 to double
  %17 = fmul double %13, %16
  store double %17, ptr %12, align 8, !tbaa !9
  %18 = add nuw nsw i64 %11, 1
  %19 = icmp eq i64 %18, %4
  br i1 %19, label %9, label %10, !llvm.loop !45
}

define internal fastcc noundef i32 @wrong(double noundef %0, double noundef %1) unnamed_addr #5 {
  %3 = fcmp une double %0, %1
  %4 = zext i1 %3 to i32
  ret i32 %4
}

define internal void @down(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %16, label %9

9:                                                ; preds = %16, %6
  %10 = phi double [ 0.000000e+00, %6 ], [ %25, %16 ]
  %11 = getelementptr inbounds %struct.Tag, ptr %0, i64 %4
  %12 = sub nsw i64 %3, %4
  %13 = icmp sgt i64 %12, 0
  br i1 %13, label %14, label %28

14:                                               ; preds = %9
  %15 = shl nuw nsw i64 %12, 1
  br label %30

16:                                               ; preds = %6, %16
  %17 = phi double [ %25, %16 ], [ 0.000000e+00, %6 ]
  %18 = phi i64 [ %26, %16 ], [ 0, %6 ]
  %19 = getelementptr inbounds %struct.Tag, ptr %0, i64 %18
  %20 = load double, ptr %19, align 8, !tbaa !21
  %21 = getelementptr inbounds %struct.Tag, ptr %0, i64 %18, i32 1
  %22 = load ptr, ptr %21, align 8, !tbaa !24
  %23 = load i64, ptr %22, align 8, !tbaa !46
  %24 = sitofp i64 %23 to double
  %25 = tail call double @llvm.fmuladd.f64(double %20, double %24, double %17)
  %26 = add nuw nsw i64 %18, 1
  %27 = icmp eq i64 %26, %4
  br i1 %27, label %9, label %16, !llvm.loop !47

28:                                               ; preds = %30, %9
  %29 = phi double [ %10, %9 ], [ %36, %30 ]
  store double %29, ptr %5, align 8, !tbaa !5
  ret void

30:                                               ; preds = %14, %30
  %31 = phi i64 [ %33, %30 ], [ %15, %14 ]
  %32 = phi double [ %36, %30 ], [ %10, %14 ]
  %33 = add nsw i64 %31, -1
  %34 = getelementptr inbounds double, ptr %11, i64 %33
  %35 = load double, ptr %34, align 8, !tbaa !5
  %36 = tail call double @llvm.fmuladd.f64(double %35, double %35, double %32)
  %37 = icmp sgt i64 %31, 1
  br i1 %37, label %30, label %28, !llvm.loop !48
}

define internal void @place(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %16, label %9

9:                                                ; preds = %16, %6
  %10 = phi double [ 0.000000e+00, %6 ], [ %25, %16 ]
  %11 = getelementptr inbounds %struct.Tag, ptr %0, i64 0, i32 1
  %12 = load ptr, ptr %11, align 8, !tbaa !24
  %13 = getelementptr inbounds i64, ptr %12, i64 1
  %14 = load i64, ptr %13, align 8, !tbaa !46
  %15 = getelementptr inbounds i8, ptr %0, i64 %14
  br label %29

16:                                               ; preds = %6, %16
  %17 = phi double [ %25, %16 ], [ 0.000000e+00, %6 ]
  %18 = phi i64 [ %26, %16 ], [ 0, %6 ]
  %19 = getelementptr inbounds %struct.Tag, ptr %0, i64 %18
  %20 = load double, ptr %19, align 8, !tbaa !21
  %21 = getelementptr inbounds %struct.Tag, ptr %0, i64 %18, i32 1
  %22 = load ptr, ptr %21, align 8, !tbaa !24
  %23 = load i64, ptr %22, align 8, !tbaa !46
  %24 = sitofp i64 %23 to double
  %25 = tail call double @llvm.fmuladd.f64(double %20, double %24, double %17)
  %26 = add nuw nsw i64 %18, 1
  %27 = icmp eq i64 %26, %4
  br i1 %27, label %9, label %16, !llvm.loop !49

28:                                               ; preds = %29
  store double %34, ptr %5, align 8, !tbaa !5
  ret void

29:                                               ; preds = %9, %29
  %30 = phi i64 [ 0, %9 ], [ %35, %29 ]
  %31 = phi double [ %10, %9 ], [ %34, %29 ]
  %32 = getelementptr inbounds double, ptr %15, i64 %30
  %33 = load double, ptr %32, align 8, !tbaa !5
  %34 = tail call double @llvm.fmuladd.f64(double %33, double %33, double %31)
  %35 = add nuw nsw i64 %30, 1
  %36 = icmp eq i64 %35, 4
  br i1 %36, label %28, label %29, !llvm.loop !50
}

define internal void @fixed(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #4 {
  %7 = alloca [2 x [2 x double]], align 16
  %8 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %8, i1 false)
  %9 = icmp sgt i64 %4, 0
  br i1 %9, label %15, label %10

10:                                               ; preds = %15, %6
  %11 = phi double [ 0.000000e+00, %6 ], [ %23, %15 ]
  call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %7) #10
  %12 = getelementptr inbounds %struct.Num, ptr %0, i64 %4
  call void @llvm.memcpy.p0.p0.i64(ptr noundef nonnull align 16 dereferenceable(32) %7, ptr noundef nonnull align 8 dereferenceable(32) %12, i64 32, i1 false)
  %13 = icmp sgt i64 %4, 9
  %14 = zext i1 %13 to i64
  br label %26

15:                                               ; preds = %6, %15
  %16 = phi i64 [ %24, %15 ], [ 0, %6 ]
  %17 = phi double [ %23, %15 ], [ 0.000000e+00, %6 ]
  %18 = getelementptr inbounds %struct.Num, ptr %0, i64 %16
  %19 = load double, ptr %18, align 8, !tbaa !9
  %20 = getelementptr inbounds %struct.Num, ptr %0, i64 %16, i32 1
  %21 = load i64, ptr %20, align 8, !tbaa !12
  %22 = sitofp i64 %21 to double
  %23 = tail call double @llvm.fmuladd.f64(double %19, double %22, double %17)
  %24 = add nuw nsw i64 %16, 1
  %25 = icmp eq i64 %24, %4
  br i1 %25, label %10, label %15, !llvm.loop !51

26:                                               ; preds = %10, %33
  %27 = phi i1 [ true, %10 ], [ false, %33 ]
  %28 = phi i64 [ 0, %10 ], [ 1, %33 ]
  %29 = phi double [ %11, %10 ], [ %42, %33 ]
  %30 = getelementptr inbounds [2 x [2 x double]], ptr %7, i64 0, i64 %28, i64 %14
  %31 = load double, ptr %30, align 8, !tbaa !5
  br label %34

32:                                               ; preds = %33
  store double %42, ptr %5, align 8, !tbaa !5
  call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %7) #10
  ret void

33:                                               ; preds = %34
  br i1 %27, label %26, label %32, !llvm.loop !52

34:                                               ; preds = %26, %34
  %35 = phi i1 [ true, %26 ], [ false, %34 ]
  %36 = phi i64 [ 0, %26 ], [ 1, %34 ]
  %37 = phi double [ %29, %26 ], [ %42, %34 ]
  %38 = getelementptr inbounds [2 x [2 x double]], ptr %7, i64 0, i64 %28, i64 %36
  %39 = load double, ptr %38, align 8, !tbaa !5
  %40 = fmul double %39, %39
  %41 = tail call double @llvm.fmuladd.f64(double %31, double 0.000000e+00, double %40)
  %42 = fadd double %37, %41
  br i1 %35, label %34, label %33, !llvm.loop !53
}

define internal void @counted(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture noundef %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %14, label %9

9:                                                ; preds = %14, %6
  %10 = phi double [ 0.000000e+00, %6 ], [ %23, %14 ]
  %11 = getelementptr inbounds %struct.Tag, ptr %0, i64 %4
  %12 = sub nsw i64 %3, %4
  %13 = shl nsw i64 %12, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 8 %2, ptr align 8 %11, i64 %13, i1 false)
  br label %27

14:                                               ; preds = %6, %14
  %15 = phi i64 [ %24, %14 ], [ 0, %6 ]
  %16 = phi double [ %23, %14 ], [ 0.000000e+00, %6 ]
  %17 = getelementptr inbounds %struct.Tag, ptr %0, i64 %15
  %18 = load double, ptr %17, align 8, !tbaa !21
  %19 = getelementptr inbounds %struct.Tag, ptr %0, i64 %15, i32 1
  %20 = load ptr, ptr %19, align 8, !tbaa !24
  %21 = load i64, ptr %20, align 8, !tbaa !46
  %22 = sitofp i64 %21 to double
  %23 = tail call double @llvm.fmuladd.f64(double %18, double %22, double %16)
  %24 = add nuw nsw i64 %15, 1
  %25 = icmp eq i64 %24, %4
  br i1 %25, label %9, label %14, !llvm.loop !54

26:                                               ; preds = %27
  store double %32, ptr %5, align 8, !tbaa !5
  ret void

27:                                               ; preds = %9, %27
  %28 = phi i64 [ 0, %9 ], [ %33, %27 ]
  %29 = phi double [ %10, %9 ], [ %32, %27 ]
  %30 = getelementptr inbounds double, ptr %2, i64 %28
  %31 = load double, ptr %30, align 8, !tbaa !5
  %32 = tail call double @llvm.fmuladd.f64(double %31, double %31, double %29)
  %33 = add nuw nsw i64 %28, 1
  %34 = icmp eq i64 %33, 4
  br i1 %34, label %26, label %27, !llvm.loop !55
}

define internal void @given(ptr noalias noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %12, label %9

9:                                                ; preds = %12, %6
  %10 = phi double [ 0.000000e+00, %6 ], [ %21, %12 ]
  %11 = tail call fastcc ptr @behind(ptr noundef %0, i64 noundef %4)
  br label %25

12:                                               ; preds = %6, %12
  %13 = phi double [ %21, %12 ], [ 0.000000e+00, %6 ]
  %14 = phi i64 [ %22, %12 ], [ 0, %6 ]
  %15 = getelementptr inbounds %struct.Tag, ptr %0, i64 %14
  %16 = load double, ptr %15, align 8, !tbaa !21
  %17 = getelementptr inbounds %struct.Tag, ptr %0, i64 %14, i32 1
  %18 = load ptr, ptr %17, align 8, !tbaa !24
  %19 = load i64, ptr %18, align 8, !tbaa !46
  %20 = sitofp i64 %19 to double
  %21 = tail call double @llvm.fmuladd.f64(double %16, double %20, double %13)
  %22 = add nuw nsw i64 %14, 1
  %23 = icmp eq i64 %22, %4
  br i1 %23, label %9, label %12, !llvm.loop !56

24:                                               ; preds = %25
  store double %30, ptr %5, align 8, !tbaa !5
  ret void

25:                                               ; preds = %9, %25
  %26 = phi i64 [ 0, %9 ], [ %31, %25 ]
  %27 = phi double [ %10, %9 ], [ %30, %25 ]
  %28 = getelementptr inbounds double, ptr %11, i64 %26
  %29 = load double, ptr %28, align 8, !tbaa !5
  %30 = tail call double @llvm.fmuladd.f64(double %29, double %29, double %27)
  %31 = add nuw nsw i64 %26, 1
  %32 = icmp eq i64 %31, 4
  br i1 %32, label %24, label %25, !llvm.loop !57
}

define internal void @walked(ptr noalias noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %15, label %9

9:                                                ; preds = %15, %6
  %10 = phi double [ 0.000000e+00, %6 ], [ %24, %15 ]
  %11 = getelementptr inbounds %struct.Tag, ptr %0, i64 %4
  %12 = getelementptr inbounds double, ptr %11, i64 4
  %13 = tail call fastcc double @walk(ptr noundef %11, ptr noundef nonnull %12)
  %14 = fadd double %10, %13
  store double %14, ptr %5, align 8, !tbaa !5
  ret void

15:                                               ; preds = %6, %15
  %16 = phi double [ %24, %15 ], [ 0.000000e+00, %6 ]
  %17 = phi i64 [ %25, %15 ], [ 0, %6 ]
  %18 = getelementptr inbounds %struct.Tag, ptr %0, i64 %17
  %19 = load double, ptr %18, align 8, !tbaa !21
  %20 = getelementptr inbounds %struct.Tag, ptr %0, i64 %17, i32 1
  %21 = load ptr, ptr %20, align 8, !tbaa !24
  %22 = load i64, ptr %21, align 8, !tbaa !46
  %23 = sitofp i64 %22 to double
  %24 = tail call double @llvm.fmuladd.f64(double %19, double %23, double %16)
  %25 = add nuw nsw i64 %17, 1
  %26 = icmp eq i64 %25, %4
  br i1 %26, label %9, label %15, !llvm.loop !58
}

define internal void @late(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = shl nsw i64 %4, 2
  %9 = getelementptr inbounds i8, ptr %0, i64 %8
  %10 = icmp sgt i64 %4, 0
  br i1 %10, label %15, label %11

11:                                               ; preds = %15, %6
  %12 = phi double [ 0.000000e+00, %6 ], [ %24, %15 ]
  %13 = load double, ptr %0, align 8, !tbaa !5
  %14 = fmul double %12, %13
  store double %14, ptr %5, align 8, !tbaa !5
  ret void

15:                                               ; preds = %6, %15
  %16 = phi i64 [ %25, %15 ], [ 0, %6 ]
  %17 = phi double [ %24, %15 ], [ 0.000000e+00, %6 ]
  %18 = getelementptr inbounds %struct.Tag, ptr %9, i64 %16
  %19 = load double, ptr %18, align 8, !tbaa !21
  %20 = getelementptr inbounds %struct.Tag, ptr %9, i64 %16, i32 1
  %21 = load ptr, ptr %20, align 8, !tbaa !24
  %22 = load i64, ptr %21, align 8, !tbaa !46
  %23 = sitofp i64 %22 to double
  %24 = tail call double @llvm.fmuladd.f64(double %19, double %23, double %17)
  %25 = add nuw nsw i64 %16, 1
  %26 = icmp eq i64 %25, %4
  br i1 %26, label %11, label %15, !llvm.loop !59
}

declare void @llvm.memcpy.p0.p0.i64(ptr noalias nocapture writeonly, ptr noalias nocapture readonly, i64, i1 immarg) #7

define internal void @table(ptr noalias nocapture noundef %0, ptr noalias nocapture noundef readonly %1, ptr noalias nocapture readnone %2, i64 noundef %3, i64 noundef %4, ptr noalias nocapture noundef writeonly %5) #6 {
  %7 = shl nsw i64 %3, 4
  tail call void @llvm.memcpy.p0.p0.i64(ptr align 1 %0, ptr align 1 %1, i64 %7, i1 false)
  %8 = icmp sgt i64 %4, 0
  br i1 %8, label %18, label %11

9:                                                ; preds = %27
  %10 = icmp eq i64 %29, 0
  br label %11

11:                                               ; preds = %9, %6
  %12 = phi i1 [ true, %6 ], [ %10, %9 ]
  %13 = getelementptr inbounds %struct.Key, ptr %0, i64 %4
  %14 = sub nsw i64 %3, %4
  %15 = icmp sgt i64 %14, 0
  br i1 %15, label %16, label %32

16:                                               ; preds = %11
  %17 = shl nuw nsw i64 %14, 1
  br label %35

18:                                               ; preds = %6, %27
  %19 = phi i64 [ %29, %27 ], [ 0, %6 ]
  %20 = phi i64 [ %30, %27 ], [ 0, %6 ]
  %21 = getelementptr inbounds %struct.Key, ptr %0, i64 %20, i32 1
  %22 = load double, ptr %21, align 8, !tbaa !40
  %23 = fcmp ogt double %22, 3.000000e+00
  br i1 %23, label %24, label %27

24:                                               ; preds = %18
  %25 = getelementptr inbounds %struct.Key, ptr %0, i64 %20
  %26 = load i64, ptr %25, align 8, !tbaa !38
  br label %27

27:                                               ; preds = %18, %24
  %28 = phi i64 [ %26, %24 ], [ 0, %18 ]
  %29 = add nsw i64 %28, %19
  %30 = add nuw nsw i64 %20, 1
  %31 = icmp eq i64 %30, %4
  br i1 %31, label %9, label %18, !llvm.loop !60

32:                                               ; preds = %35, %11
  %33 = phi double [ 0.000000e+00, %11 ], [ %42, %35 ]
  %34 = select i1 %12, double 0.000000e+00, double %33
  store double %34, ptr %5, align 8, !tbaa !5
  ret void

35:                                               ; preds = %16, %35
  %36 = phi i64 [ %38, %35 ], [ %17, %16 ]
  %37 = phi double [ %42, %35 ], [ 0.000000e+00, %16 ]
  %38 = add nsw i64 %36, -1
  %39 = getelementptr inbounds ptr, ptr %13, i64 %38
  %40 = load ptr, ptr %39, align 8, !tbaa !42
  %41 = load double, ptr %40, align 8, !tbaa !5
  %42 = tail call double @llvm.fmuladd.f64(double %41, double %41, double %37)
  %43 = icmp sgt i64 %36, 1
  br i1 %43, label %35, label %32, !llvm.loop !61
}

declare double @llvm.fmuladd.f64(double, double, double) #8

define internal fastcc ptr @behind(ptr noundef readnone %0, i64 noundef %1) unnamed_addr #5 {
  %3 = getelementptr inbounds %struct.Tag, ptr %0, i64 %1
  ret ptr %3
}

define internal fastcc double @walk(ptr noundef readonly %0, ptr noundef readnone %1) unnamed_addr #9 {
  %3 = icmp eq ptr %0, %1
  br i1 %3, label %11, label %4

4:                                                ; preds = %2, %4
  %5 = phi double [ %8, %4 ], [ 0.000000e+00, %2 ]
  %6 = phi ptr [ %9, %4 ], [ %0, %2 ]
  %7 = load double, ptr %6, align 8, !tbaa !5
  %8 = tail call double @llvm.fmuladd.f64(double %7, double %7, double %5)
  %9 = getelementptr inbounds double, ptr %6, i64 1
  %10 = icmp eq ptr %9, %1
  br i1 %10, label %11, label %4, !llvm.loop !62

11:                                               ; preds = %4, %2
  %12 = phi double [ 0.000000e+00, %2 ], [ %8, %4 ]
  ret double %12
}

attributes #0 = { nounwind uwtable }
attributes #1 = { mustprogress nocallback nofree nosync nounwind willreturn }
attributes #2 = { mustprogress nocallback nofree nounwind willreturn }
attributes #4 = { nofree noinline norecurse nosync nounwind uwtable }
attributes #5 = { mustprogress nofree noinline norecurse nosync nounwind willreturn uwtable }
attributes #6 = { nofree noinline norecurse nosync nounwind uwtable }
attributes #7 = { mustprogress nocallback nofree nounwind willreturn }
attributes #8 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn }
attributes #9 = { nofree noinline norecurse nosync nounwind uwtable }
attributes #10 = { nounwind }

!0 = !{i32 1, !"wchar_size", i32 4}
!1 = !{i32 8, !"PIC Level", i32 2}
!2 = !{i32 7, !"PIE Level", i32 2}
!3 = !{i32 7, !"uwtable", i32 2}
!4 = !{!"Ubuntu clang version 18.1.8 (20ubuntu8)"}
!5 = !{!6, !6, i64 0}
!6 = !{!"double", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !6, i64 0}
!10 = !{!"Num", !6, i64 0, !11, i64 8}
!11 = !{!"long", !7, i64 0}
!12 = !{!10, !11, i64 8}
!13 = distinct !{!13, !14, !15}
!14 = !{!"llvm.loop.mustprogress"}
!15 = !{!"llvm.loop.unroll.disable"}
!16 = !{!17, !17, i64 0}
!17 = !{!"int", !7, i64 0}
!18 = !{i32 0, i32 2}
!19 = distinct !{!19, !14, !15}
!20 = distinct !{!20, !14, !15}
!21 = !{!22, !6, i64 0}
!22 = !{!"Tag", !6, i64 0, !23, i64 8}
!23 = !{!"any pointer", !7, i64 0}
!24 = !{!22, !23, i64 8}
!25 = distinct !{!25, !14, !15}
!26 = distinct !{!26, !14, !15}
!27 = distinct !{!27, !14, !15}
!28 = distinct !{!28, !14, !15}
!29 = distinct !{!29, !14, !15}
!30 = distinct !{!30, !14, !15}
!31 = distinct !{!31, !14, !15}
!32 = distinct !{!32, !14, !15}
!33 = distinct !{!33, !14, !15}
!34 = distinct !{!34, !14, !15}
!35 = distinct !{!35, !14, !15}
!36 = distinct !{!36, !14, !15}
!37 = distinct !{!37, !14, !15}
!38 = !{!39, !11, i64 0}
!39 = !{!"Key", !11, i64 0, !6, i64 8}
!40 = !{!39, !6, i64 8}
!41 = distinct !{!41, !14, !15}
!42 = !{!23, !23, i64 0}
!43 = distinct !{!43, !14, !15}
!44 = distinct !{!44, !14, !15}
!45 = distinct !{!45, !14, !15}
!46 = !{!11, !11, i64 0}
!47 = distinct !{!47, !14, !15}
!48 = distinct !{!48, !14, !15}
!49 = distinct !{!49, !14, !15}
!50 = distinct !{!50, !14, !15}
!51 = distinct !{!51, !14, !15}
!52 = distinct !{!52, !14, !15}
!53 = distinct !{!53, !14, !15}
!54 = distinct !{!54, !14, !15}
!55 = distinct !{!55, !14, !15}
!56 = distinct !{!56, !14, !15}
!57 = distinct !{!57, !14, !15}
!58 = distinct !{!58, !14, !15}
!59 = distinct !{!59, !14, !15}
!60 = distinct !{!60, !14, !15}
!61 = distinct !{!61, !14, !15}
!62 = distinct !{!62, !14, !15}
