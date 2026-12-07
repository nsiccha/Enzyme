; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; Zeroing memory reached through a pointer loaded from an active argument
; overwrites the adjoint of that memory, so the reverse pass zeroes its shadow.
; The memset is the only access to that memory here, and the argument is
; noalias, as a Julia array whose header the function does not write.

declare void @__enzyme_autodiff(...)

declare void @llvm.memset.p0i8.i64(i8* nocapture writeonly, i8, i64, i1)

declare void @g()

define void @f(double** noalias nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,-1]:Pointer, [-1,-1,-1]:Float@double}" %arr, i64 %n) {
entry:
  %data = load double*, double** %arr, align 8
  %p = bitcast double* %data to i8*
  call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %n, i1 false)
  call void @g() "enzyme_inactive"
  ret void
}

define void @df(double** %x, double** %dx, i64 %n) {
  tail call void (...) @__enzyme_autodiff(void (double**, i64)* @f, metadata !"enzyme_dup", double** %x, double** %dx, i64 %n)
  ret void
}

; CHECK: define internal void @diffef(double** noalias nocapture readonly "enzyme_type"="{[-1]:Pointer, [-1,-1]:Pointer, [-1,-1,-1]:Float@double}" %arr, double** nocapture "enzyme_type"="{[-1]:Pointer, [-1,-1]:Pointer, [-1,-1,-1]:Float@double}" %"arr'", i64 %n)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %"data'ipl" = load double*, double** %"arr'", align 8
; CHECK-NEXT:   %data = load double*, double** %arr, align 8
; CHECK-NEXT:   %"p'ipc" = bitcast double* %"data'ipl" to i8*
; CHECK-NEXT:   %p = bitcast double* %data to i8*
; CHECK-NEXT:   call void @llvm.memset.p0i8.i64(i8* %p, i8 0, i64 %n, i1 false)
; The call to g separates the forward pass from the reverse pass.
; CHECK-NEXT:   call void @g()
; CHECK-NEXT:   call void @llvm.memset.p0i8.i64(i8* %"p'ipc", i8 0, i64 %n, i1 false)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
