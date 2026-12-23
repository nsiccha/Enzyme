; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers=0 -passes="enzyme-promote-slots" -S | FileCheck %s; fi

; With typed pointers a slot that holds a pointer is also stored and loaded as
; another pointer type, through a cast of its address. The value is cast where
; it is stored or read as the other type.

define double* @casts(i1 %c, double* %p, i8* %q) {
entry:
  %slot = alloca double*, align 8
  %raw = bitcast double** %slot to i8**
  br i1 %c, label %a, label %b

a:
  store double* %p, double** %slot, align 8
  br label %m

b:
  store i8* %q, i8** %raw, align 8
  br label %m

m:
  %res = load double*, double** %slot, align 8
  ret double* %res
}

define i8* @castread(i1 %c, double* %p, double* %q) {
entry:
  %slot = alloca double*, align 8
  br i1 %c, label %a, label %m

a:
  store double* %p, double** %slot, align 8
  br label %m

m:
  %raw = bitcast double** %slot to i8**
  %res = load i8*, i8** %raw, align 8, !invariant.group !0
  ret i8* %res
}

; A cast that also escapes leaves the slot for LLVM.

declare void @use(i8**)

define double* @escapes(i1 %c, double* %p) {
entry:
  %slot = alloca double*, align 8
  %raw = bitcast double** %slot to i8**
  br i1 %c, label %a, label %m

a:
  store double* %p, double** %slot, align 8
  call void @use(i8** %raw)
  br label %m

m:
  %res = load double*, double** %slot, align 8
  ret double* %res
}

!0 = !{}

; CHECK-LABEL: define double* @casts(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: b:
; CHECK-NEXT:   %0 = bitcast i8* %q to double*
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double* {{(\[ %0, %b \], \[ %p, %a \]|\[ %p, %a \], \[ %0, %b \])}}
; CHECK-NEXT:   ret double* %slot1

; CHECK-LABEL: define i8* @castread(
; CHECK-NOT: alloca
; CHECK-NOT: store
; CHECK: m:
; CHECK-NEXT:   %slot1 = phi double* {{(\[ %p, %a \], \[ undef, %entry \]|\[ undef, %entry \], \[ %p, %a \])}}
; CHECK-NEXT:   %0 = bitcast double* %slot1 to i8*
; CHECK-NEXT:   ret i8* %0

; CHECK-LABEL: define double* @escapes(
; CHECK: %slot = alloca
; CHECK: %res = load
