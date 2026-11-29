; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

define dso_local double* @f(double* %x, i64 %arg) {
entry:
  %call = call noalias double* @realloc(double* %x, i64 %arg)
  ret double* %call
}

declare dso_local noalias double* @realloc(double*, i64)

define dso_local double* @df(double* %x, double* %dx) {
entry:
  %call = call double* (i8*, ...) @__enzyme_fwddiff(i8* bitcast (double* (double*,i64)* @f to i8*), double* %x, double* %dx, i64 3)
  ret double* %call
}

declare dso_local double* @__enzyme_fwddiff(i8*, ...)

; The shadow is reallocated unless it is the primal buffer itself, which the
; primal call has already reallocated.

; CHECK: define internal double* @fwddiffef(double* %x, double* %"x'", i64 %arg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %call = call noalias double* @realloc(double* %x, i64 %arg)
; CHECK-NEXT:   %0 = icmp eq double* %x, %"x'"
; CHECK-NEXT:   %1 = icmp ne double* %x, null
; CHECK-NEXT:   %2 = and i1 %0, %1
; CHECK-NEXT:   br i1 %2, label %__enzyme_checked_realloc.exit, label %grow.i

; CHECK: grow.i:
; CHECK-NEXT:   %3 = call noalias double* @realloc(double* %"x'", i64 %arg)
; CHECK-NEXT:   br label %__enzyme_checked_realloc.exit

; CHECK: __enzyme_checked_realloc.exit:
; CHECK-NEXT:   %4 = phi double* [ %call, %entry ], [ %3, %grow.i ]
; CHECK-NEXT:   ret double* %4
; CHECK-NEXT: }
