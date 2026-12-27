; RUN: if [ %llvmver -ge 15 ]; then not %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s; fi

; Another file holds the table, so its addresses are not known. The derivative
; called a function through a null pointer, without an error.

@table = external constant [2 x i32], align 4

define internal void @square(ptr %t) {
entry:
  %v = load double, ptr %t, align 8
  %m = fmul double %v, %v
  store double %m, ptr %t, align 8
  ret void
}

define internal void @twice(ptr %t) {
entry:
  %v = load double, ptr %t, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %t, align 8
  ret void
}

define void @apply(ptr %x, i64 %i) {
entry:
  %offset = shl i64 %i, 2
  %step = call ptr @llvm.load.relative.i64(ptr @table, i64 %offset)
  %slot = getelementptr inbounds { double, ptr }, ptr %step, i64 0, i32 1
  %f = load ptr, ptr %slot, align 8
  call void %f(ptr %x)
  ret void
}

define void @dapply(ptr %x, ptr %dx, i64 %i) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @apply, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  ret void
}

declare ptr @llvm.load.relative.i64(ptr, i64)
declare void @__enzyme_fwddiff(...)

; CHECK: cannot find shadow for   %step = call ptr @llvm.load.relative.i64(ptr @table, i64 %offset)
