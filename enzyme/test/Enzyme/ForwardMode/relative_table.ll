; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; LLVM turns a constant table of addresses into one of distances from the table
; to save relocations. A distance has no shadow, so Enzyme reads the addresses.

@square_step = private constant { double, ptr } { double 3.000000e+00, ptr @square }
@twice_step = private constant { double, ptr } { double 4.000000e+00, ptr @twice }
@table = private unnamed_addr constant [2 x i32] [i32 trunc (i64 sub (i64 ptrtoint (ptr @square_step to i64), i64 ptrtoint (ptr @table to i64)) to i32), i32 trunc (i64 sub (i64 ptrtoint (ptr @twice_step to i64), i64 ptrtoint (ptr @table to i64)) to i32)], align 4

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

; CHECK-NOT: @table =
; CHECK: @table.addresses = private unnamed_addr constant [2 x ptr] [ptr @square_step, ptr @twice_step]

; CHECK: define void @apply(ptr %x, i64 %i)
; CHECK-NEXT: entry:
; CHECK-NOT: load.relative
; CHECK: %[[slot:.+]] = getelementptr inbounds [2 x ptr], ptr @table.addresses, i64 0, i64 %i
; CHECK-NEXT: %step = load ptr, ptr %[[slot]]

; CHECK: define internal void @fwddiffeapply(ptr %x, ptr %"x'", i64 %i)
; CHECK: %"step'ipl" = load ptr, ptr %
