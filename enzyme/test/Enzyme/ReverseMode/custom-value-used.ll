; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -S | FileCheck %s; fi

; The function that is differentiated stores what a function with a custom rule
; returns. That function has a body and accesses no memory, so Enzyme calls both passes
; of the rule from one wrapper, which returns the value before the gradients.

define internal double @augment_sq(double %x) {
entry:
  %m = fmul double %x, %x
  ret double %m
}

define internal { double } @gradient_sq(double %x, double %differet) {
entry:
  %x2 = fmul double %x, 2.000000e+00
  %dx = fmul double %x2, %differet
  %r = insertvalue { double } undef, double %dx, 0
  ret { double } %r
}

define internal double @sq(double %x) #0 !enzyme_augment !0 !enzyme_gradient !1 {
entry:
  %m = fmul double %x, %x
  ret double %m
}

define void @store_sq(ptr %q, ptr %o) {
entry:
  %x = load double, ptr %q, !tbaa !4
  %r = call double @sq(double %x)
  store double %r, ptr %o, !tbaa !4
  ret void
}

define void @dstore_sq(ptr %q, ptr %dq, ptr %o, ptr %do) {
entry:
  call void (...) @__enzyme_autodiff(ptr @store_sq, ptr %q, ptr %dq, ptr %o, ptr %do)
  ret void
}

; The same with a constant argument, two gradients and a tape.

define internal { ptr, double } @augment_scale(double %x, double %y, double %c) {
entry:
  %yc = fmul double %y, %c
  %m = fmul double %x, %yc
  %tape = call ptr @malloc(i64 8)
  store double %yc, ptr %tape
  %r0 = insertvalue { ptr, double } undef, ptr %tape, 0
  %r1 = insertvalue { ptr, double } %r0, double %m, 1
  ret { ptr, double } %r1
}

define internal { double, double, double } @gradient_scale(double %x, double %y, double %c, double %differet, ptr %tape) {
entry:
  %yc = load double, ptr %tape
  call void @free(ptr %tape)
  %dx = fmul double %differet, %yc
  %xc = fmul double %x, %c
  %dy = fmul double %differet, %xc
  %xy = fmul double %x, %y
  %dc = fmul double %differet, %xy
  %r0 = insertvalue { double, double, double } undef, double %dx, 0
  %r1 = insertvalue { double, double, double } %r0, double %dy, 1
  %r2 = insertvalue { double, double, double } %r1, double %dc, 2
  ret { double, double, double } %r2
}

define internal double @scale(double %x, double %y, double %c) #0 !enzyme_augment !2 !enzyme_gradient !3 {
entry:
  %yc = fmul double %y, %c
  %m = fmul double %x, %yc
  ret double %m
}

define void @store_scale(ptr %q, double %c, ptr %o) {
entry:
  %x = load double, ptr %q, !tbaa !4
  %p = getelementptr inbounds double, ptr %q, i64 1
  %y = load double, ptr %p, !tbaa !4
  %r = call double @scale(double %x, double %y, double %c)
  store double %r, ptr %o, !tbaa !4
  ret void
}

define void @dstore_scale(ptr %q, ptr %dq, double %c, ptr %o, ptr %do) {
entry:
  call void (...) @__enzyme_autodiff(ptr @store_scale, ptr %q, ptr %dq, metadata !"enzyme_const", double %c, ptr %o, ptr %do)
  ret void
}

declare ptr @malloc(i64)

declare void @free(ptr)

declare void @__enzyme_autodiff(...)

attributes #0 = { noinline nounwind readnone }

!0 = !{ptr @augment_sq}
!1 = !{ptr @gradient_sq}
!2 = !{ptr @augment_scale}
!3 = !{ptr @gradient_scale}
!4 = !{!5, !5, i64 0}
!5 = !{!"double", !6, i64 0}
!6 = !{!"omnipotent char", !7, i64 0}
!7 = !{!"Simple C++ TBAA"}

; CHECK: define internal void @diffestore_sq(ptr {{.*}}%q, ptr {{.*}}%"q'", ptr {{.*}}%o, ptr {{.*}}%"o'")
; CHECK-NEXT: entry:
; CHECK-NEXT:   %x = load double, ptr %q
; CHECK-NEXT:   %[[seed:.+]] = load double, ptr %"o'"
; CHECK-NEXT:   store double 0.000000e+00, ptr %"o'"
; CHECK-NEXT:   %[[res:.+]] = call { double, double } @fixgradient_sq(double %x, double %[[seed]])
; CHECK-NEXT:   %[[dx:.+]] = extractvalue { double, double } %[[res]], 1
; CHECK-NEXT:   %[[val:.+]] = extractvalue { double, double } %[[res]], 0
; CHECK-NEXT:   store double %[[val]], ptr %o
; CHECK-NEXT:   %[[old:.+]] = load double, ptr %"q'"
; CHECK-NEXT:   %[[new:.+]] = fadd {{.*}}double %[[old]], %[[dx]]
; CHECK-NEXT:   store double %[[new]], ptr %"q'"
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

; CHECK: define internal { double, double } @fixgradient_sq(double %arg0, double %arg1)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[val:.+]] = call double @augment_sq(double %arg0)
; CHECK-NEXT:   %[[grad:.+]] = call { double } @gradient_sq(double %arg0, double %arg1)
; CHECK-NEXT:   %[[r0:.+]] = insertvalue { double, double } undef, double %[[val]], 0
; CHECK-NEXT:   %[[dx:.+]] = extractvalue { double } %[[grad]], 0
; CHECK-NEXT:   %[[r1:.+]] = insertvalue { double, double } %[[r0]], double %[[dx]], 1
; CHECK-NEXT:   ret { double, double } %[[r1]]
; CHECK-NEXT: }

; CHECK: define internal void @diffestore_scale(
; CHECK:   %[[res:.+]] = call { double, double, double } @fixgradient_scale(double %x, double %y, double %c, double %{{.+}})
; CHECK-NEXT:   %[[dx:.+]] = extractvalue { double, double, double } %[[res]], 1
; CHECK-NEXT:   %[[dy:.+]] = extractvalue { double, double, double } %[[res]], 2
; CHECK-NEXT:   %[[val:.+]] = extractvalue { double, double, double } %[[res]], 0
; CHECK-NEXT:   store double %[[val]], ptr %o
; CHECK:   fadd {{.*}}double %{{.+}}, %[[dy]]
; CHECK:   fadd {{.*}}double %{{.+}}, %[[dx]]

; CHECK: define internal { double, double, double } @fixgradient_scale(double %arg0, double %arg1, double %arg2, double %arg3)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %[[aug:.+]] = call { ptr, double } @fixaugment_scale(double %arg0, double %arg1, double %arg2)
; CHECK-NEXT:   %[[val:.+]] = extractvalue { ptr, double } %[[aug]], 1
; CHECK-NEXT:   %[[tape:.+]] = extractvalue { ptr, double } %[[aug]], 0
; CHECK-NEXT:   %[[grad:.+]] = call { double, double } @[[rev:.+]](double %arg0, double %arg1, double %arg2, double %arg3, ptr %[[tape]])
; CHECK-NEXT:   %[[r0:.+]] = insertvalue { double, double, double } undef, double %[[val]], 0
; CHECK-NEXT:   %[[dx:.+]] = extractvalue { double, double } %[[grad]], 0
; CHECK-NEXT:   %[[r1:.+]] = insertvalue { double, double, double } %[[r0]], double %[[dx]], 1
; CHECK-NEXT:   %[[dy:.+]] = extractvalue { double, double } %[[grad]], 1
; CHECK-NEXT:   %[[r2:.+]] = insertvalue { double, double, double } %[[r1]], double %[[dy]], 2
; CHECK-NEXT:   ret { double, double, double } %[[r2]]
; CHECK-NEXT: }
