; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg)" -enzyme-preopt=false -S | FileCheck %s; fi

; @make returns a {data, length} pair of a fresh allocation, and its callers
; freeze the pair before they extract the data pointer, as the loop vectorizer
; leaves it. The freeze's shadow is the freeze of the call's shadow, and the
; reverse pass writes and reads the array's shadow, so the call's shadow return
; is needed: in @f directly, and in @inner, whose status @outer reads, through
; its augmented pass and the tape. Without it, invertPointerM asserted "cannot
; find deal with ptr that isnt arg" when the store's reverse needed the shadow.

declare noalias ptr @malloc(i64)

define { ptr, i64 } @make(i64 %n) {
entry:
  %bytes = shl i64 %n, 3
  %p = call noalias ptr @malloc(i64 %bytes)
  %a = insertvalue { ptr, i64 } undef, ptr %p, 0
  %b = insertvalue { ptr, i64 } %a, i64 %n, 1
  ret { ptr, i64 } %b
}

define double @f(ptr %x, i64 %n) {
entry:
  %arr = call { ptr, i64 } @make(i64 %n)
  %fr = freeze { ptr, i64 } %arr
  %p = extractvalue { ptr, i64 } %fr, 0
  br label %body

body:
  %v = load double, ptr %x
  %m = fmul double %v, 2.0
  store double %m, ptr %p
  %l = load double, ptr %p
  %sq = fmul double %l, %l
  ret double %sq
}

define i32 @inner(ptr %x, i64 %n, ptr %out) {
entry:
  %arr = call { ptr, i64 } @make(i64 %n)
  %fr = freeze { ptr, i64 } %arr
  %p = extractvalue { ptr, i64 } %fr, 0
  br label %body

body:
  %v = load double, ptr %x
  %m = fmul double %v, 2.0
  store double %m, ptr %p
  %l = load double, ptr %p
  %sq = fmul double %l, %l
  store double %sq, ptr %out
  ret i32 0
}

define double @outer(ptr %x, i64 %n) {
entry:
  %out = alloca double
  %status = call i32 @inner(ptr %x, i64 %n, ptr %out)
  %ok = icmp eq i32 %status, 0
  %l = load double, ptr %out
  %r = select i1 %ok, double %l, double 1.0e300
  ret double %r
}

declare void @__enzyme_autodiff(...)

define void @test_f(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @f, ptr %x, ptr %dx, i64 %n)
  ret void
}

define void @test_outer(ptr %x, ptr %dx, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @outer, ptr %x, ptr %dx, i64 %n)
  ret void
}

; CHECK: define internal void @diffef(ptr {{.*}}%x, ptr {{.*}}%"x'", i64 %n, double %differeturn)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %arr_augmented = call { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } @augmented_make(i64 %n)
; CHECK-NEXT:   %subcache = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } %arr_augmented, 0
; CHECK-NEXT:   %arr = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } %arr_augmented, 1
; CHECK-NEXT:   %"arr'ac" = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } %arr_augmented, 2
; CHECK-NEXT:   %"fr'ipf" = freeze { ptr, i64 } %"arr'ac"
; CHECK-NEXT:   %fr = freeze { ptr, i64 } %arr
; CHECK-NEXT:   %p = extractvalue { ptr, i64 } %fr, 0
; CHECK-NEXT:   %"p'ipev" = extractvalue { ptr, i64 } %"fr'ipf", 0
; CHECK-NEXT:   %v = load double, ptr %x, align 8
; CHECK-NEXT:   %m = fmul double %v, 2.000000e+00
; CHECK-NEXT:   store double %m, ptr %p, align 8
; CHECK-NEXT:   %l = load double, ptr %p, align 8
; CHECK-NEXT:   %0 = fmul fast double %differeturn, %l
; CHECK-NEXT:   %1 = fmul fast double %differeturn, %l
; CHECK-NEXT:   %2 = fadd fast double %0, %1
; CHECK-NEXT:   %3 = load double, ptr %"p'ipev", align 8
; CHECK-NEXT:   %4 = fadd fast double %3, %2
; CHECK-NEXT:   store double %4, ptr %"p'ipev", align 8
; CHECK-NEXT:   %5 = load double, ptr %"p'ipev", align 8
; CHECK-NEXT:   store double 0.000000e+00, ptr %"p'ipev", align 8
; CHECK-NEXT:   %6 = fmul fast double %5, 2.000000e+00
; CHECK-NEXT:   %7 = load double, ptr %"x'", align 8
; CHECK-NEXT:   %8 = fadd fast double %7, %6
; CHECK-NEXT:   store double %8, ptr %"x'", align 8
; CHECK-NEXT:   call void @diffemake(i64 %n, { ptr, ptr } %subcache)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }

; CHECK: define internal { { { ptr, ptr }, { ptr, i64 }, { ptr, i64 }, double }, i32 } @augmented_inner(
; CHECK:   %arr_augmented = call { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } @augmented_make(i64 %n)
; CHECK:   %"arr'ac" = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 } } %arr_augmented, 2
; CHECK-NEXT:   %[[tp:.+]] = getelementptr inbounds { { ptr, ptr }, { ptr, i64 }, { ptr, i64 }, double }, ptr %0, i32 0, i32 2
; CHECK-NEXT:   store { ptr, i64 } %"arr'ac", ptr %[[tp]], align 8

; CHECK: define internal void @diffeinner(ptr {{.*}}%x, ptr {{.*}}%"x'", i64 %n, ptr {{.*}}%out, ptr {{.*}}%"out'", { { ptr, ptr }, { ptr, i64 }, { ptr, i64 }, double } %tapeArg)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %tapeArg1 = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 }, double } %tapeArg, 0
; CHECK-NEXT:   %"arr'ip_phi" = extractvalue { { ptr, ptr }, { ptr, i64 }, { ptr, i64 }, double } %tapeArg, 2
; CHECK-NEXT:   %"fr'ipf" = freeze { ptr, i64 } %"arr'ip_phi"
; CHECK-NEXT:   %"p'ipev" = extractvalue { ptr, i64 } %"fr'ipf", 0
; CHECK:   store double %{{.+}}, ptr %"p'ipev", align 8
; CHECK:   call void @diffemake(i64 %n, { ptr, ptr } %tapeArg1)
; CHECK-NEXT:   ret void
