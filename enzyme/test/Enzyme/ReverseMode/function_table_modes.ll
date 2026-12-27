; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S | FileCheck %s; fi

; The shadow of a table of functions holds their derivatives for one mode and
; one number of derivatives, so any other needs a shadow of its own. The linker
; keeps one copy of @shared, which another file can differentiate in another
; mode, so its shadows are internal.

@table = private unnamed_addr constant [2 x ptr] [ptr @square, ptr @twice]
@shared = linkonce_odr constant [1 x ptr] [ptr @square]

define void @square(ptr %t) {
entry:
  %v = load double, ptr %t, align 8
  %m = fmul double %v, %v
  store double %m, ptr %t, align 8
  ret void
}

define void @twice(ptr %t) {
entry:
  %v = load double, ptr %t, align 8
  %m = fmul double %v, 2.000000e+00
  store double %m, ptr %t, align 8
  ret void
}

define void @apply(ptr %x, i64 %i) {
entry:
  %slot = getelementptr inbounds [2 x ptr], ptr @table, i64 0, i64 %i
  %f = load ptr, ptr %slot, align 8
  call void %f(ptr %x)
  %g = load ptr, ptr @shared, align 8
  call void %g(ptr %x)
  ret void
}

define void @derivatives(ptr %x, ptr %dx, ptr %dx2, i64 %i) {
entry:
  call void (...) @__enzyme_fwddiff(ptr @apply, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  call void (...) @__enzyme_autodiff(ptr @apply, metadata !"enzyme_dup", ptr %x, ptr %dx, i64 %i)
  call void (...) @__enzyme_autodiff(ptr @apply, metadata !"enzyme_width", i64 2, metadata !"enzyme_dup", ptr %x, ptr %dx, ptr %dx2, i64 %i)
  ret void
}

declare void @__enzyme_fwddiff(...)
declare void @__enzyme_autodiff(...)

; CHECK-DAG: @[[fwd:table_shadow[.0-9]*]] = private unnamed_addr constant [2 x ptr] [ptr @"_enzyme_forward_square'", ptr @"_enzyme_forward_twice'"]
; CHECK-DAG: @[[rev:table_shadow[.0-9]*]] = private unnamed_addr constant [2 x ptr] [ptr @"_enzyme_reverse_square'", ptr @"_enzyme_reverse_twice'"]
; CHECK-DAG: @[[rev2:table_shadow[.0-9]*]] = private unnamed_addr constant [2 x ptr] [ptr @"_enzyme_reverse2_square'", ptr @"_enzyme_reverse2_twice'"]
; CHECK-DAG: @{{shared_shadow[.0-9]*}} = internal constant [1 x ptr] [ptr @"_enzyme_forward_square'"]
; CHECK-DAG: @{{shared_shadow[.0-9]*}} = internal constant [1 x ptr] [ptr @"_enzyme_reverse_square'"]
; CHECK-DAG: @"_enzyme_reverse2_square'" = internal constant { ptr, ptr } { ptr @select_augmented_square{{[.0-9]*}}, ptr @select_diffe2square }

; CHECK: define internal void @fwddiffeapply(ptr %x, ptr %"x'", i64 %i)
; CHECK: getelementptr inbounds [2 x ptr], ptr @[[fwd]], i64 0, i64 %i
; CHECK: define internal void @diffeapply(ptr %x, ptr %"x'", i64 %i)
; CHECK: getelementptr inbounds [2 x ptr], ptr @[[rev]], i64 0, i64 %i
; CHECK: define internal void @diffe2apply(ptr %x, [2 x ptr] %"x'", i64 %i)
; CHECK: getelementptr inbounds [2 x ptr], ptr @[[rev2]], i64 0, i64 %i
; CHECK: call { ptr } %{{.+}}(ptr %x, [2 x ptr] %"x'")
