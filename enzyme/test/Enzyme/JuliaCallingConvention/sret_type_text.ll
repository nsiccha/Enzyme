; RUN: %opt %newLoadEnzyme -S -passes=enzyme-fixup-julia < %s | FileCheck %s

; The enzyme_sret attribute names its type in LLVM's own syntax, which a module
; written out and read back in another process still names: a literal struct
; by its structure, a named struct by its name (here one that needs quoting,
; whose quotes the attribute value escapes as \22).

%"struct.std::box" = type { [2 x double], double, i64 }

define void @caller(double %arg, { [2 x double], double, i64 }* %sret_box) {
entry:
  %res = call i8* @literal_callee({ [2 x double], double, i64 }* writeonly "enzyme_sret"="{ [2 x double], double, i64 }" %sret_box, double %arg)
  ret void
}

define internal fastcc i8* @literal_callee({ [2 x double], double, i64 }* noalias nocapture nofree noundef nonnull writeonly align 8 dereferenceable(32) "enzyme_sret"="{ [2 x double], double, i64 }" %0, double %1) {
top:
  store { [2 x double], double, i64 } { [2 x double] [double 1.0, double 2.0], double 3.0, i64 4 }, { [2 x double], double, i64 }* %0, align 8
  ret i8* null
}

define void @named_caller(double %arg, %"struct.std::box"* %sret_box) {
entry:
  %res = call i8* @named_callee(%"struct.std::box"* writeonly "enzyme_sret"="%\22struct.std::box\22" %sret_box, double %arg)
  ret void
}

define internal fastcc i8* @named_callee(%"struct.std::box"* noalias nocapture nofree noundef nonnull writeonly align 8 dereferenceable(32) "enzyme_sret"="%\22struct.std::box\22" %0, double %1) {
top:
  store %"struct.std::box" { [2 x double] [double 1.0, double 2.0], double 3.0, i64 4 }, %"struct.std::box"* %0, align 8
  ret i8* null
}

; CHECK-LABEL: define void @caller(double %arg, { [2 x double], double, i64 }* %sret_box)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %stack_sret = alloca { i8*, { [2 x double], double, i64 } }, align 8
; CHECK-NEXT:   %0 = getelementptr inbounds { i8*, { [2 x double], double, i64 } }, { i8*, { [2 x double], double, i64 } }* %stack_sret, i32 0, i32 1
; CHECK-NEXT:   call void @literal_callee({ i8*, { [2 x double], double, i64 } }* sret({ i8*, { [2 x double], double, i64 } }) %stack_sret, double %arg)
; CHECK-NEXT:   %1 = getelementptr inbounds { i8*, { [2 x double], double, i64 } }, { i8*, { [2 x double], double, i64 } }* %stack_sret, i32 0, i32 0
; CHECK-NEXT:   %res = load i8*, i8** %1, align 8
; CHECK-NEXT:   %2 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %sret_box, i64 0, i32 0, i32 0
; CHECK-NEXT:   %3 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %0, i64 0, i32 0, i32 0
; CHECK-NEXT:   %4 = load double, double* %3, align 8
; CHECK-NEXT:   store double %4, double* %2, align 8
; CHECK-NEXT:   %5 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %sret_box, i64 0, i32 0, i32 1
; CHECK-NEXT:   %6 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %0, i64 0, i32 0, i32 1
; CHECK-NEXT:   %7 = load double, double* %6, align 8
; CHECK-NEXT:   store double %7, double* %5, align 8
; CHECK-NEXT:   %8 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %sret_box, i64 0, i32 1
; CHECK-NEXT:   %9 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %0, i64 0, i32 1
; CHECK-NEXT:   %10 = load double, double* %9, align 8
; CHECK-NEXT:   store double %10, double* %8, align 8
; CHECK-NEXT:   %11 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %sret_box, i64 0, i32 2
; CHECK-NEXT:   %12 = getelementptr inbounds { [2 x double], double, i64 }, { [2 x double], double, i64 }* %0, i64 0, i32 2
; CHECK-NEXT:   %13 = load i64, i64* %12, align 4
; CHECK-NEXT:   store i64 %13, i64* %11, align 4
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
;
; CHECK-LABEL: define void @named_caller(double %arg, %"struct.std::box"* %sret_box)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %stack_sret = alloca { i8*, %"struct.std::box" }, align 8
; CHECK-NEXT:   %0 = getelementptr inbounds { i8*, %"struct.std::box" }, { i8*, %"struct.std::box" }* %stack_sret, i32 0, i32 1
; CHECK-NEXT:   call void @named_callee({ i8*, %"struct.std::box" }* sret({ i8*, %"struct.std::box" }) %stack_sret, double %arg)
; CHECK-NEXT:   %1 = getelementptr inbounds { i8*, %"struct.std::box" }, { i8*, %"struct.std::box" }* %stack_sret, i32 0, i32 0
; CHECK-NEXT:   %res = load i8*, i8** %1, align 8
; CHECK-NEXT:   %2 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %sret_box, i64 0, i32 0, i32 0
; CHECK-NEXT:   %3 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %0, i64 0, i32 0, i32 0
; CHECK-NEXT:   %4 = load double, double* %3, align 8
; CHECK-NEXT:   store double %4, double* %2, align 8
; CHECK-NEXT:   %5 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %sret_box, i64 0, i32 0, i32 1
; CHECK-NEXT:   %6 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %0, i64 0, i32 0, i32 1
; CHECK-NEXT:   %7 = load double, double* %6, align 8
; CHECK-NEXT:   store double %7, double* %5, align 8
; CHECK-NEXT:   %8 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %sret_box, i64 0, i32 1
; CHECK-NEXT:   %9 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %0, i64 0, i32 1
; CHECK-NEXT:   %10 = load double, double* %9, align 8
; CHECK-NEXT:   store double %10, double* %8, align 8
; CHECK-NEXT:   %11 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %sret_box, i64 0, i32 2
; CHECK-NEXT:   %12 = getelementptr inbounds %"struct.std::box", %"struct.std::box"* %0, i64 0, i32 2
; CHECK-NEXT:   %13 = load i64, i64* %12, align 4
; CHECK-NEXT:   store i64 %13, i64* %11, align 4
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
;
; CHECK-LABEL: define internal fastcc void @literal_callee({ i8*, { [2 x double], double, i64 } }* noalias sret({ i8*, { [2 x double], double, i64 } }) %0, double %1)
; CHECK-NEXT: top:
; CHECK-NEXT:   %2 = getelementptr inbounds { i8*, { [2 x double], double, i64 } }, { i8*, { [2 x double], double, i64 } }* %0, i32 0, i32 1
; CHECK-NEXT:   store { [2 x double], double, i64 } { [2 x double] [double 1.000000e+00, double 2.000000e+00], double 3.000000e+00, i64 4 }, { [2 x double], double, i64 }* %2, align 8
; CHECK-NEXT:   %3 = getelementptr inbounds { i8*, { [2 x double], double, i64 } }, { i8*, { [2 x double], double, i64 } }* %0, i32 0, i32 0
; CHECK-NEXT:   store i8* null, i8** %3, align 8
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
;
; CHECK-LABEL: define internal fastcc void @named_callee({ i8*, %"struct.std::box" }* noalias sret({ i8*, %"struct.std::box" }) %0, double %1)
; CHECK-NEXT: top:
; CHECK-NEXT:   %2 = getelementptr inbounds { i8*, %"struct.std::box" }, { i8*, %"struct.std::box" }* %0, i32 0, i32 1
; CHECK-NEXT:   store %"struct.std::box" { [2 x double] [double 1.000000e+00, double 2.000000e+00], double 3.000000e+00, i64 4 }, %"struct.std::box"* %2, align 8
; CHECK-NEXT:   %3 = getelementptr inbounds { i8*, %"struct.std::box" }, { i8*, %"struct.std::box" }* %0, i32 0, i32 0
; CHECK-NEXT:   store i8* null, i8** %3, align 8
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
