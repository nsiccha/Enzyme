; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 17 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; Slots that stay for LLVM's own promotion: one store that dominates the load,
; one store of a constant that does not, one block, a volatile access, a load whose !range would be lost, an address that escapes, a load of
; another type, and a slot that debug information describes.

declare void @use(ptr)
declare void @llvm.dbg.declare(metadata, metadata, metadata)

define double @onestore(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define double @oneconstant(i1 %c, i1 %d) {
entry:
  %slot = alloca double, align 8
  br label %loop

loop:
  %res = load double, ptr %slot, align 8
  br i1 %c, label %a, label %latch

a:
  store double 3.000000e+00, ptr %slot, align 8
  br label %latch

latch:
  br i1 %d, label %loop, label %done

done:
  ret double %res
}

define double @oneblock(double %v) {
entry:
  %slot = alloca double, align 8
  br label %a

a:
  store double %v, ptr %slot, align 8
  %x = load double, ptr %slot, align 8
  store double %x, ptr %slot, align 8
  %res = load double, ptr %slot, align 8
  ret double %res
}

define double @volatile(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  store volatile double 1.000000e+00, ptr %slot, align 8
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define i8 @ranged(i1 %c) {
entry:
  %slot = alloca i8, align 1
  store i8 0, ptr %slot, align 1
  br i1 %c, label %a, label %m

a:
  store i8 1, ptr %slot, align 1
  br label %m

m:
  %res = load i8, ptr %slot, align 1, !range !0
  ret i8 %res
}

define double @escapes(i1 %c, double %v) {
entry:
  %slot = alloca double, align 8
  store double %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  store double 1.000000e+00, ptr %slot, align 8
  call void @use(ptr %slot)
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

define i32 @narrow(i1 %c, i64 %v) {
entry:
  %slot = alloca i64, align 8
  store i64 %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  store i64 1, ptr %slot, align 8
  br label %m

m:
  %res = load i32, ptr %slot, align 4
  ret i32 %res
}

define double @described(i1 %c, double %v) !dbg !5 {
entry:
  %slot = alloca double, align 8
  call void @llvm.dbg.declare(metadata ptr %slot, metadata !9, metadata !DIExpression()), !dbg !11
  store double %v, ptr %slot, align 8
  br i1 %c, label %a, label %m

a:
  store double 1.000000e+00, ptr %slot, align 8
  br label %m

m:
  %res = load double, ptr %slot, align 8
  ret double %res
}

!llvm.dbg.cu = !{!1}
!llvm.module.flags = !{!3}

!0 = !{i8 0, i8 2}
!1 = distinct !DICompileUnit(language: DW_LANG_C99, file: !2, producer: "t", isOptimized: false, runtimeVersion: 0, emissionKind: FullDebug)
!2 = !DIFile(filename: "t.c", directory: "/")
!3 = !{i32 2, !"Debug Info Version", i32 3}
!5 = distinct !DISubprogram(name: "described", scope: !2, file: !2, line: 1, type: !6, spFlags: DISPFlagDefinition, unit: !1)
!6 = !DISubroutineType(types: !7)
!7 = !{}
!9 = !DILocalVariable(name: "slot", scope: !5, file: !2, line: 1, type: !10)
!10 = !DIBasicType(name: "double", size: 64, encoding: DW_ATE_float)
!11 = !DILocation(line: 1, scope: !5)

; CHECK-LABEL: define double @onestore(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define double @oneconstant(
; CHECK: %slot = alloca
; CHECK: %res = load
; CHECK: store double 3.000000e+00

; CHECK-LABEL: define double @oneblock(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define double @volatile(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define i8 @ranged(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define double @escapes(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define i32 @narrow(
; CHECK: %slot = alloca
; CHECK: %res = load

; CHECK-LABEL: define double @described(
; CHECK: %slot = alloca
; CHECK: %res = load
