; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s

; A buffer that holds integers only is inactive, so it is its own shadow. The
; buffer realloc grows it into is returned beside active memory, to a caller
; that takes the whole result as active, and has a shadow. The shadow call must
; not reallocate the old buffer a second time: the primal call has already
; reallocated it, and may have moved it. This is the tape of a reverse pass
; that forward mode differentiates: the integer cache of an unrolled loop
; beside a cache of values.

declare noalias i8* @malloc(i64)

declare i8* @realloc(i8*, i64)

define { double*, i64* } @grow(double %x) {
entry:
  %values = call noalias i8* @malloc(i64 8)
  %value = bitcast i8* %values to double*
  store double %x, double* %value, align 8
  %buffer = call noalias i8* @malloc(i64 16)
  %first = bitcast i8* %buffer to i64*
  store i64 1, i64* %first, align 8
  %second = getelementptr inbounds i64, i64* %first, i64 1
  store i64 2, i64* %second, align 8
  %grown = call i8* @realloc(i8* %buffer, i64 32)
  %cells = bitcast i8* %grown to i64*
  %third = getelementptr inbounds i64, i64* %cells, i64 2
  store i64 3, i64* %third, align 8
  %tape0 = insertvalue { double*, i64* } undef, double* %value, 0
  %tape = insertvalue { double*, i64* } %tape0, i64* %cells, 1
  ret { double*, i64* } %tape
}

define { double*, i64* } @dgrow(double %x) {
entry:
  %res = call { double*, i64* } (i8*, ...) @__enzyme_fwddiff(i8* bitcast ({ double*, i64* } (double)* @grow to i8*), double %x, double 1.000000e+00)
  ret { double*, i64* } %res
}

declare { double*, i64* } @__enzyme_fwddiff(i8*, ...)

; Two shadows of a buffer the caller passes: each is checked against the primal
; buffer on its own, and a realloc under another name and type gets a helper
; of its own.
define double* @regrow(double* %x, i64 %size) {
entry:
  %call = call double* @realloc_doubles(double* %x, i64 %size)
  ret double* %call
}

declare double* @realloc_doubles(double*, i64) "enzyme_math"="realloc"

define [2 x double*] @dregrow(double* %x, double* %dx1, double* %dx2) {
entry:
  %res = call [2 x double*] (i8*, ...) @__enzyme_fwddiff2(i8* bitcast (double* (double*, i64)* @regrow to i8*), metadata !"enzyme_width", i64 2, double* %x, double* %dx1, double* %dx2, i64 24)
  ret [2 x double*] %res
}

declare [2 x double*] @__enzyme_fwddiff2(i8*, ...)

; CHECK: define internal { double*, i64* } @fwddiffegrow(double %x, double %"x'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = call noalias i8* @malloc(i64 8)
; CHECK-NEXT:   %"value'ipc" = bitcast i8* %0 to double*
; CHECK-NEXT:   store double %"x'", double* %"value'ipc", align 8
; CHECK-NEXT:   %buffer = call noalias i8* @malloc(i64 16)
; CHECK-NEXT:   %first = bitcast i8* %buffer to i64*
; CHECK-NEXT:   store i64 1, i64* %first, align 8
; CHECK-NEXT:   %second = getelementptr inbounds i64, i64* %first, i64 1
; CHECK-NEXT:   store i64 2, i64* %second, align 8
; CHECK-NEXT:   %grown = call i8* @realloc(i8* %buffer, i64 32)
; CHECK-NEXT:   %1 = icmp ne i8* %buffer, null
; CHECK-NEXT:   br i1 %1, label %__enzyme_checked_realloc.exit, label %grow.i

; CHECK: grow.i:
; CHECK-NEXT:   %2 = call i8* @realloc(i8* %buffer, i64 32)
; CHECK-NEXT:   br label %__enzyme_checked_realloc.exit

; CHECK: __enzyme_checked_realloc.exit:
; CHECK-NEXT:   %3 = phi i8* [ %grown, %entry ], [ %2, %grow.i ]
; CHECK-NEXT:   %"cells'ipc" = bitcast i8* %3 to i64*
; CHECK-NEXT:   %cells = bitcast i8* %grown to i64*
; CHECK-NEXT:   %"third'ipg" = getelementptr inbounds i64, i64* %"cells'ipc", i64 2
; CHECK-NEXT:   %third = getelementptr inbounds i64, i64* %cells, i64 2
; CHECK-NEXT:   store i64 3, i64* %"third'ipg", align 8
; CHECK-NEXT:   store i64 3, i64* %third, align 8
; CHECK-NEXT:   %"tape0'ipiv" = insertvalue { double*, i64* } zeroinitializer, double* %"value'ipc", 0
; CHECK-NEXT:   %"tape'ipiv" = insertvalue { double*, i64* } %"tape0'ipiv", i64* %"cells'ipc", 1
; CHECK-NEXT:   ret { double*, i64* } %"tape'ipiv"
; CHECK-NEXT: }

; CHECK: define internal i8* @__enzyme_checked_realloc(i8* %primal, i8* %shadow, i8* %grown, i64 %size)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %0 = icmp eq i8* %primal, %shadow
; CHECK-NEXT:   %1 = icmp ne i8* %primal, null
; CHECK-NEXT:   %2 = and i1 %0, %1
; CHECK-NEXT:   br i1 %2, label %end, label %grow

; CHECK: grow:
; CHECK-NEXT:   %3 = call i8* @realloc(i8* %shadow, i64 %size)
; CHECK-NEXT:   br label %end

; CHECK: end:
; CHECK-NEXT:   %4 = phi i8* [ %grown, %entry ], [ %3, %grow ]
; CHECK-NEXT:   ret i8* %4
; CHECK-NEXT: }

; CHECK: define internal [2 x double*] @fwddiffe2regrow(double* %x, [2 x double*] %"x'", i64 %size)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %call = call double* @realloc_doubles(double* %x, i64 %size)
; CHECK-NEXT:   %0 = extractvalue [2 x double*] %"x'", 0
; CHECK-NEXT:   %1 = icmp eq double* %x, %0
; CHECK-NEXT:   %2 = icmp ne double* %x, null
; CHECK-NEXT:   %3 = and i1 %1, %2
; CHECK-NEXT:   br i1 %3, label %__enzyme_checked_realloc_realloc_doubles.exit, label %grow.i

; CHECK: grow.i:
; CHECK-NEXT:   %4 = call double* @realloc_doubles(double* %0, i64 %size)
; CHECK-NEXT:   br label %__enzyme_checked_realloc_realloc_doubles.exit

; CHECK: __enzyme_checked_realloc_realloc_doubles.exit:
; CHECK-NEXT:   %5 = phi double* [ %call, %entry ], [ %4, %grow.i ]
; CHECK-NEXT:   %6 = insertvalue [2 x double*] undef, double* %5, 0
; CHECK-NEXT:   %7 = extractvalue [2 x double*] %"x'", 1
; CHECK-NEXT:   %8 = icmp eq double* %x, %7
; CHECK-NEXT:   %9 = icmp ne double* %x, null
; CHECK-NEXT:   %10 = and i1 %8, %9
; CHECK-NEXT:   br i1 %10, label %__enzyme_checked_realloc_realloc_doubles.exit2, label %grow.i1

; CHECK: grow.i1:
; CHECK-NEXT:   %11 = call double* @realloc_doubles(double* %7, i64 %size)
; CHECK-NEXT:   br label %__enzyme_checked_realloc_realloc_doubles.exit2

; CHECK: __enzyme_checked_realloc_realloc_doubles.exit2:
; CHECK-NEXT:   %12 = phi double* [ %call, %__enzyme_checked_realloc_realloc_doubles.exit ], [ %11, %grow.i1 ]
; CHECK-NEXT:   %13 = insertvalue [2 x double*] %6, double* %12, 1
; CHECK-NEXT:   ret [2 x double*] %13
; CHECK-NEXT: }
