; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,instsimplify,%simplifycfg),verify" -S | FileCheck %s; fi

; The reverse pass of a split derivative only gets the primal of an argument of
; its callee if it may read it. Here functions pass a sum they compute to a call
; of themselves, or of each other: to add it to what they store needs no primal
; in the reverse pass, so nothing is taped. A function that calls itself
; allocates its tape, so the tape cost one allocation in every call.

target triple = "x86_64-unknown-linux-gnu"

declare void @__enzyme_autodiff(...)

; c[lo:hi] = s + cumsum(v[lo:hi]), returns sum(v[lo:hi])
define internal double @prefix(ptr noalias %c, ptr noalias %v, double %s, i64 %lo, i64 %hi) {
entry:
  %len = sub i64 %hi, %lo
  %leaf = icmp slt i64 %len, 1
  br i1 %leaf, label %base, label %split

base:
  %pv = getelementptr inbounds double, ptr %v, i64 %lo
  %x = load double, ptr %pv
  %y = fadd double %s, %x
  %pc = getelementptr inbounds double, ptr %c, i64 %lo
  store double %y, ptr %pc
  ret double %x

split:
  %both = add i64 %lo, %hi
  %mid = ashr i64 %both, 1
  %a = call double @prefix(ptr %c, ptr %v, double %s, i64 %lo, i64 %mid)
  %s2 = fadd double %s, %a
  %next = add i64 %mid, 1
  %b = call double @prefix(ptr %c, ptr %v, double %s2, i64 %next, i64 %hi)
  %r = fadd double %a, %b
  ret double %r
}

; The same, where a leaf stores the square of the sum.
define internal double @square(ptr noalias %c, ptr noalias %v, double %s, i64 %lo, i64 %hi) {
entry:
  %len = sub i64 %hi, %lo
  %leaf = icmp slt i64 %len, 1
  br i1 %leaf, label %base, label %split

base:
  %pv = getelementptr inbounds double, ptr %v, i64 %lo
  %x = load double, ptr %pv
  %y = fadd double %s, %x
  %y2 = fmul double %y, %y
  %pc = getelementptr inbounds double, ptr %c, i64 %lo
  store double %y2, ptr %pc
  ret double %x

split:
  %both = add i64 %lo, %hi
  %mid = ashr i64 %both, 1
  %a = call double @square(ptr %c, ptr %v, double %s, i64 %lo, i64 %mid)
  %s2 = fadd double %s, %a
  %next = add i64 %mid, 1
  %b = call double @square(ptr %c, ptr %v, double %s2, i64 %next, i64 %hi)
  %r = fadd double %a, %b
  ret double %r
}

; Two functions that call each other: both only scale and add.
define internal double @even(ptr noalias %c, double %s, i64 %n) {
entry:
  %done = icmp eq i64 %n, 0
  br i1 %done, label %exit, label %rec
rec:
  %pc = getelementptr inbounds double, ptr %c, i64 %n
  %x = load double, ptr %pc
  store double %s, ptr %pc
  %s2 = fadd double %s, %x
  %m = sub i64 %n, 1
  %r = call double @odd(ptr %c, double %s2, i64 %m)
  store double 0.0, ptr %pc
  ret double %r
exit:
  ret double %s
}

define internal double @odd(ptr noalias %c, double %t, i64 %n) {
entry:
  %t2 = fmul double %t, 5.000000e-01
  %r = call double @even(ptr %c, double %t2, i64 %n)
  ret double %r
}

; The same, where one of them divides by its argument.
define internal double @evendiv(ptr noalias %c, double %s, i64 %n) {
entry:
  %done = icmp eq i64 %n, 0
  br i1 %done, label %exit, label %rec
rec:
  %pc = getelementptr inbounds double, ptr %c, i64 %n
  %x = load double, ptr %pc
  store double %s, ptr %pc
  %s2 = fadd double %s, %x
  %m = sub i64 %n, 1
  %r = call double @odddiv(ptr %c, double %s2, i64 %m)
  store double 0.0, ptr %pc
  ret double %r
exit:
  ret double %s
}

define internal double @odddiv(ptr noalias %c, double %t, i64 %n) {
entry:
  %t2 = fdiv double 1.000000e+00, %t
  %r = call double @evendiv(ptr %c, double %t2, i64 %n)
  ret double %r
}

; As Enzyme.jl marks a function that may be differentiated in another module: its
; body is what is differentiated, so nothing is taped here either.
define internal double @marked(ptr noalias %c, ptr noalias %v, double %s, i64 %lo, i64 %hi) #0 {
entry:
  %len = sub i64 %hi, %lo
  %leaf = icmp slt i64 %len, 1
  br i1 %leaf, label %base, label %split

base:
  %pv = getelementptr inbounds double, ptr %v, i64 %lo
  %x = load double, ptr %pv
  %y = fadd double %s, %x
  %pc = getelementptr inbounds double, ptr %c, i64 %lo
  store double %y, ptr %pc
  ret double %x

split:
  %both = add i64 %lo, %hi
  %mid = ashr i64 %both, 1
  %a = call double @marked(ptr %c, ptr %v, double %s, i64 %lo, i64 %mid)
  %s2 = fadd double %s, %a
  %next = add i64 %mid, 1
  %b = call double @marked(ptr %c, ptr %v, double %s2, i64 %next, i64 %hi)
  %r = fadd double %a, %b
  ret double %r
}

; With any other value of the attribute, a rule may read the primals.
define internal double @ruled(ptr noalias %c, ptr noalias %v, double %s, i64 %lo, i64 %hi) #1 {
entry:
  %len = sub i64 %hi, %lo
  %leaf = icmp slt i64 %len, 1
  br i1 %leaf, label %base, label %split

base:
  %pv = getelementptr inbounds double, ptr %v, i64 %lo
  %x = load double, ptr %pv
  %y = fadd double %s, %x
  %pc = getelementptr inbounds double, ptr %c, i64 %lo
  store double %y, ptr %pc
  ret double %x

split:
  %both = add i64 %lo, %hi
  %mid = ashr i64 %both, 1
  %a = call double @ruled(ptr %c, ptr %v, double %s, i64 %lo, i64 %mid)
  %s2 = fadd double %s, %a
  %next = add i64 %mid, 1
  %b = call double @ruled(ptr %c, ptr %v, double %s2, i64 %next, i64 %hi)
  %r = fadd double %a, %b
  ret double %r
}

; A provider may answer with a derivative made from other code (see
; EnzymeExternalKeysIgnoredPrimals in CApi.h), which may read the primal.
define internal double @provided(ptr noalias %c, ptr noalias %v, double %s, i64 %lo, i64 %hi) #2 {
entry:
  %len = sub i64 %hi, %lo
  %leaf = icmp slt i64 %len, 1
  br i1 %leaf, label %base, label %split

base:
  %pv = getelementptr inbounds double, ptr %v, i64 %lo
  %x = load double, ptr %pv
  %y = fadd double %s, %x
  %pc = getelementptr inbounds double, ptr %c, i64 %lo
  store double %y, ptr %pc
  ret double %x

split:
  %both = add i64 %lo, %hi
  %mid = ashr i64 %both, 1
  %a = call double @provided(ptr %c, ptr %v, double %s, i64 %lo, i64 %mid)
  %s2 = fadd double %s, %a
  %next = add i64 %mid, 1
  %b = call double @provided(ptr %c, ptr %v, double %s2, i64 %next, i64 %hi)
  %r = fadd double %a, %b
  ret double %r
}

define void @run(ptr noalias %c, ptr noalias %v, i64 %n) {
entry:
  %p = call double @prefix(ptr %c, ptr %v, double 0.0, i64 0, i64 %n)
  ret void
}

define void @runsquare(ptr noalias %c, ptr noalias %v, i64 %n) {
entry:
  %p = call double @square(ptr %c, ptr %v, double 0.0, i64 0, i64 %n)
  ret void
}

define void @runmarked(ptr noalias %c, ptr noalias %v, i64 %n) {
entry:
  %p = call double @marked(ptr %c, ptr %v, double 0.0, i64 0, i64 %n)
  ret void
}

define void @runruled(ptr noalias %c, ptr noalias %v, i64 %n) {
entry:
  %p = call double @ruled(ptr %c, ptr %v, double 0.0, i64 0, i64 %n)
  ret void
}

define void @runprovided(ptr noalias %c, ptr noalias %v, i64 %n) {
entry:
  %p = call double @provided(ptr %c, ptr %v, double 0.0, i64 0, i64 %n)
  ret void
}

define void @test(ptr %c, ptr %dc, ptr %v, ptr %dv, double %s, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(ptr @run, ptr %c, ptr %dc, ptr %v, ptr %dv, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @runsquare, ptr %c, ptr %dc, ptr %v, ptr %dv, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @even, ptr %c, ptr %dc, double %s, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @evendiv, ptr %c, ptr %dc, double %s, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @runmarked, ptr %c, ptr %dc, ptr %v, ptr %dv, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @runruled, ptr %c, ptr %dc, ptr %v, ptr %dv, i64 %n)
  call void (...) @__enzyme_autodiff(ptr @runprovided, ptr %c, ptr %dc, ptr %v, ptr %dv, i64 %n)
  ret void
}

attributes #0 = { "enzyme_preserve_primal"="enzymejl_shared_callee" }
attributes #1 = { "enzyme_preserve_primal"="*" }
attributes #2 = { "enzyme_external_derivative" }

; CHECK: define internal double @augmented_prefix(
; CHECK-NOT: malloc
; CHECK: %a_augmented = call double @augmented_prefix(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s, i64 %lo, i64 %mid)
; CHECK-NEXT: %s2 = fadd double %s, %a_augmented
; CHECK-NEXT: %next = add i64 %mid, 1
; CHECK-NEXT: %b_augmented = call double @augmented_prefix(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s2, i64 %next, i64 %hi)
; CHECK-NEXT: %r = fadd double %a_augmented, %b_augmented

; The reverse pass of the function adds to what the shadows hold, and passes no
; primal of the sum on.
; CHECK: define internal { double } @diffeprefix.[[R:[0-9]+]]({{.*}}, double %differeturn)
; CHECK: invertsplit:
; CHECK: call { double } @diffeprefix.[[R]](ptr undef, ptr %"c'", ptr %v, ptr %"v'", double undef, i64 %next_unwrap, i64 %hi, double %differeturn)
; CHECK: call { double } @diffeprefix.[[R]](ptr undef, ptr %"c'", ptr %v, ptr %"v'", double undef, i64 %lo, i64 %mid_unwrap, double %{{.+}})

; CHECK: define internal { ptr, double } @augmented_square(
; CHECK: %malloccall = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK: %s2 = fadd double %s, %a
; CHECK-NEXT: %[[SLOT:.+]] = getelementptr inbounds { ptr, ptr, double }, ptr %malloccall, i32 0, i32 2
; CHECK-NEXT: store double %s2, ptr %[[SLOT]]
; CHECK: call { ptr, double } @augmented_square(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s2, i64 %next, i64 %hi)

; Functions that call each other still tape each other's tapes, but not the sum.
; CHECK: define internal ptr @augmented_even(
; CHECK: %s2 = fadd double %s, %x
; CHECK-NOT: store double %s2
; CHECK: call ptr @augmented_odd(ptr %c, ptr %"c'", double %s2, i64 %m)

; CHECK: define internal { ptr, double } @augmented_evendiv(
; CHECK: %s2 = fadd double %s, %x
; CHECK-NEXT: %[[SLOT:.+]] = getelementptr inbounds { ptr, double }, ptr %{{.+}}, i32 0, i32 1
; CHECK-NEXT: store double %s2, ptr %[[SLOT]]

; CHECK: define internal double @augmented_marked(
; CHECK-NOT: malloc
; CHECK: %a_augmented = call double @augmented_marked(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s, i64 %lo, i64 %mid)
; CHECK-NEXT: %s2 = fadd double %s, %a_augmented
; CHECK-NEXT: %next = add i64 %mid, 1
; CHECK-NEXT: %b_augmented = call double @augmented_marked(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s2, i64 %next, i64 %hi)
; CHECK-NEXT: %r = fadd double %a_augmented, %b_augmented

; CHECK: define internal { ptr, double } @augmented_ruled(
; CHECK: %malloccall = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK: %s2 = fadd double %s, %a
; CHECK-NEXT: %[[SLOT:.+]] = getelementptr inbounds { ptr, ptr, double }, ptr %malloccall, i32 0, i32 2
; CHECK-NEXT: store double %s2, ptr %[[SLOT]]
; CHECK: call { ptr, double } @augmented_ruled(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s2, i64 %next, i64 %hi)

; CHECK: define internal { ptr, double } @augmented_provided(
; CHECK: %malloccall = tail call noalias nonnull dereferenceable(24) dereferenceable_or_null(24) ptr @malloc(i64 24)
; CHECK: %s2 = fadd double %s, %a
; CHECK-NEXT: %[[SLOT:.+]] = getelementptr inbounds { ptr, ptr, double }, ptr %malloccall, i32 0, i32 2
; CHECK-NEXT: store double %s2, ptr %[[SLOT]]
; CHECK: call { ptr, double } @augmented_provided(ptr %c, ptr %"c'", ptr %v, ptr %"v'", double %s2, i64 %next, i64 %hi)
