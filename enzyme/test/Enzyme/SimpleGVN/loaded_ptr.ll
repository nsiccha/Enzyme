; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -simple-gvn -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="simple-gvn" -S | FileCheck %s

; A Julia pointer to an object's data (address space 13) is only valid as the
; result of a load: Julia's GC verifier rejects a cast of one to another address
; space, and its GC lowering finds the object to root through the load.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128-ni:10:11:12:13"

; The data pointer of an array, read as one and then as an untracked address.
define i8* @loaded_then_address({} addrspace(10)* noalias nocapture %array) {
entry:
  %header = bitcast {} addrspace(10)* %array to double addrspace(13)* addrspace(10)*
  %data = load double addrspace(13)*, double addrspace(13)* addrspace(10)* %header, align 8
  store double 1.000000e+00, double addrspace(13)* %data, align 8
  %raw = bitcast {} addrspace(10)* %array to i8* addrspace(10)*
  %address = load i8*, i8* addrspace(10)* %raw, align 8
  ret i8* %address
}

; CHECK: define i8* @loaded_then_address(
; CHECK-NOT: addrspacecast
; CHECK: %address = load i8*, i8* addrspace(10)* %raw
; CHECK-NEXT: ret i8* %address

; An untracked address stored in the array, then read as its data pointer.
define double @address_then_loaded({} addrspace(10)* noalias nocapture %array, i8* %address) {
entry:
  %raw = bitcast {} addrspace(10)* %array to i8* addrspace(10)*
  store i8* %address, i8* addrspace(10)* %raw, align 8
  %header = bitcast {} addrspace(10)* %array to double addrspace(13)* addrspace(10)*
  %data = load double addrspace(13)*, double addrspace(13)* addrspace(10)* %header, align 8
  %value = load double, double addrspace(13)* %data, align 8
  ret double %value
}

; CHECK: define double @address_then_loaded(
; CHECK-NOT: addrspacecast
; CHECK: %data = load double addrspace(13)*, double addrspace(13)* addrspace(10)* %header

; Two reads of the data pointer still become one.
define double @loaded_then_loaded({} addrspace(10)* noalias nocapture %array) {
entry:
  %header = bitcast {} addrspace(10)* %array to double addrspace(13)* addrspace(10)*
  %data = load double addrspace(13)*, double addrspace(13)* addrspace(10)* %header, align 8
  %header2 = bitcast {} addrspace(10)* %array to double addrspace(13)* addrspace(10)*
  %data2 = load double addrspace(13)*, double addrspace(13)* addrspace(10)* %header2, align 8
  %value = load double, double addrspace(13)* %data, align 8
  %value2 = load double, double addrspace(13)* %data2, align 8
  %sum = fadd double %value, %value2
  ret double %sum
}

; CHECK: define double @loaded_then_loaded(
; CHECK: %data = load double addrspace(13)*
; CHECK-NOT: %data2
; CHECK: %value2 = load double, double addrspace(13)* %data,
