; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,verify" -S | %lli -; fi
;
; d/dx (x * data[0])^2 is 36 for x = 2 and data[0] = 3. Force both
; sweeps by using the primal return value in a square. With a fresh
; output, the augmented helper returns only its primal result. When
; the input may be clobbered it must return the old value as well.
; Different calls of the same helper must not reuse the wrong tape.
;
; CHECK-LABEL: define internal {{.*}} @diffefresh(
; CHECK: call {{.*}}double @augmented_mul
; CHECK-LABEL: define internal {{.*}} @diffealias(
; CHECK: call {{.*}}{ double, double } @augmented_mul
; CHECK-LABEL: define internal {{.*}} @diffelater(
; CHECK: call {{.*}}{ double, double } @augmented_mul
; CHECK-LABEL: define internal {{.*}} @augmented_forward
; CHECK: call {{.*}}double @augmented_mul
; CHECK-LABEL: define internal {{.*}} @diffechanged
; CHECK: call {{.*}}{ double, double } @augmented_replace
; CHECK-LABEL: define internal {{.*}} @diffepublished
; CHECK: call {{.*}}{ double, double } @augmented_mul

declare double @__enzyme_autodiff(...)
declare noalias ptr @calloc(i64, i64)
declare void @free(ptr)

; Return x * data[0] and overwrite out[0]. A reverse sweep which reloads
; data[0] after a clobber computes zero instead of the original value.
define internal double @mul(ptr %view, ptr %out, double %x) noinline {
entry:
  %p = load ptr, ptr %view
  %a = load double, ptr %p
  %v = fmul double %a, %x
  store double 0.000000e+00, ptr %out
  ret double %v
}

define double @fresh(ptr %a, double %x) {
entry:
  %view = alloca ptr
  store ptr %a, ptr %view
  %out = call noalias ptr @calloc(i64 1, i64 8)
  %v = call double @mul(ptr %view, ptr %out, double %x)
  call void @free(ptr %out)
  %square = fmul double %v, %v
  ret double %square
}

define double @alias(ptr %a, double %x) {
entry:
  %view = alloca ptr
  store ptr %a, ptr %view
  %v = call double @mul(ptr %view, ptr %a, double %x)
  %square = fmul double %v, %v
  ret double %square
}

define double @later(ptr %a, double %x) {
entry:
  %view = alloca ptr
  store ptr %a, ptr %view
  %out = call noalias ptr @calloc(i64 1, i64 8)
  %v = call double @mul(ptr %view, ptr %out, double %x)
  store double 0.000000e+00, ptr %a
  call void @free(ptr %out)
  %square = fmul double %v, %v
  ret double %square
}

; A wrapper unpacks two views, repacks the first one and forwards the
; second pointer directly. The caller passes the views in adjacent slots.
define internal double @forward(ptr %r, ptr %w, double %x) noinline {
entry:
  %v = alloca ptr
  %data = load ptr, ptr %r
  %out = load ptr, ptr %w
  store ptr %data, ptr %v
  %ret = call double @mul(ptr %v, ptr %out, double %x)
  ret double %ret
}

define double @wrapped(ptr %a, double %x) {
entry:
  %views = alloca [2 x ptr]
  %dest = getelementptr inbounds ptr, ptr %views, i64 1
  %out = call noalias ptr @calloc(i64 1, i64 8)
  store ptr %a, ptr %views
  store ptr %out, ptr %dest
  %v = call double @forward(ptr %views, ptr %dest, double %x)
  call void @free(ptr %out)
  %square = fmul double %v, %v
  ret double %square
}

; The entry value is disjoint, but the callee replaces the field before
; reading it. An entry fact must not apply to the replacement.
define internal double @replace(ptr %view, ptr %out, double %x) noinline {
entry:
  store ptr %out, ptr %view
  %p = load ptr, ptr %view
  %a = load double, ptr %p
  %v = fmul double %a, %x
  store double 0.000000e+00, ptr %out
  ret double %v
}

define double @changed(ptr %a, double %x) {
entry:
  %view = alloca ptr
  store ptr %a, ptr %view
  %out = call noalias ptr @calloc(i64 1, i64 8)
  store double 3.000000e+00, ptr %out
  %v = call double @replace(ptr %view, ptr %out, double %x)
  call void @free(ptr %out)
  %square = fmul double %v, %v
  ret double %square
}

; A load from an argument is not necessarily borrowed. It can name
; the allocation itself if that allocation has already been published.
define double @published(ptr %slot, double %x) {
entry:
  %view = alloca ptr
  %out = call noalias ptr @calloc(i64 1, i64 8)
  store double 3.000000e+00, ptr %out
  store ptr %out, ptr %slot
  %data = load ptr, ptr %slot
  store ptr %data, ptr %view
  %v = call double @mul(ptr %view, ptr %out, double %x)
  call void @free(ptr %out)
  %square = fmul double %v, %v
  ret double %square
}

define i32 @main() {
entry:
  %a = alloca double
  store double 3.000000e+00, ptr %a
  %d1 = call double (...) @__enzyme_autodiff(ptr @fresh, metadata !"enzyme_const", ptr %a, double 2.000000e+00)
  store double 3.000000e+00, ptr %a
  %d2 = call double (...) @__enzyme_autodiff(ptr @alias, metadata !"enzyme_const", ptr %a, double 2.000000e+00)
  store double 3.000000e+00, ptr %a
  %d3 = call double (...) @__enzyme_autodiff(ptr @later, metadata !"enzyme_const", ptr %a, double 2.000000e+00)
  store double 3.000000e+00, ptr %a
  %d4 = call double (...) @__enzyme_autodiff(ptr @wrapped, metadata !"enzyme_const", ptr %a, double 2.000000e+00)
  %ok4 = fcmp oeq double %d4, 3.600000e+01
  store double 3.000000e+00, ptr %a
  %da = alloca double
  store double 0.000000e+00, ptr %da
  %d5 = call double (...) @__enzyme_autodiff(ptr @changed, metadata !"enzyme_dup", ptr %a, ptr %da, double 2.000000e+00)
  %ok5 = fcmp oeq double %d5, 3.600000e+01
  %slot = alloca ptr
  %dslot = alloca ptr
  store ptr null, ptr %slot
  store ptr null, ptr %dslot
  %d6 = call double (...) @__enzyme_autodiff(ptr @published, metadata !"enzyme_dup", ptr %slot, ptr %dslot, double 2.000000e+00)
  %ok6 = fcmp oeq double %d6, 3.600000e+01
  %ok1 = fcmp oeq double %d1, 3.600000e+01
  %ok2 = fcmp oeq double %d2, 3.600000e+01
  %ok3 = fcmp oeq double %d3, 3.600000e+01
  %ok12 = and i1 %ok1, %ok2
  %ok123 = and i1 %ok12, %ok3
  %ok45 = and i1 %ok4, %ok5
  %ok456 = and i1 %ok45, %ok6
  %ok = and i1 %ok123, %ok456
  %result = select i1 %ok, i32 0, i32 1
  ret i32 %result
}
