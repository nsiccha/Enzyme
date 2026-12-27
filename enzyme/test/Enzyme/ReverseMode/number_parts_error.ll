; RUN: if [ %llvmver -ge 15 ]; then sed -e '/(ptr @stores,/d' -e '/(ptr @loop,/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOADS; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e '/(ptr @loads,/d' -e '/(ptr @loop,/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=STORES; fi
; RUN: if [ %llvmver -ge 15 ]; then sed -e '/(ptr @loads,/d' -e '/(ptr @stores,/d' %s | not %opt %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o /dev/null 2>&1 | FileCheck %s --check-prefix=LOOP; fi

; The derivative of a double is lost where its parts are loaded or stored and
; Enzyme cannot do that at once. That is an error.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

; The second half may be another one than before the first store.
define double @loads(ptr %x, ptr %z) {
entry:
  %hp = getelementptr inbounds i8, ptr %x, i64 4
  %l = load i32, ptr %x, align 8
  store double 1.000000e+00, ptr %z, align 8
  %h = load i32, ptr %hp, align 4
  %lz = zext i32 %l to i64
  %hz = zext i32 %h to i64
  %hs = shl nuw i64 %hz, 32
  %b = or i64 %hs, %lz
  %v = bitcast i64 %b to double
  %r = fmul double %v, %v
  ret double %r
}

; The halves are stored in opposite order.
define void @stores(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %b = bitcast double %m to i64
  %l = trunc i64 %b to i32
  %s = lshr i64 %b, 32
  %h = trunc i64 %s to i32
  %hp = getelementptr inbounds i8, ptr %y, i64 4
  store i32 %l, ptr %hp, align 4
  store i32 %h, ptr %y, align 8
  ret void
}

; A loop stores one byte after the other.
define void @loop(ptr %x, ptr %y) {
entry:
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %v
  %b = bitcast double %m to i64
  br label %body

body:
  %i = phi i64 [ 0, %entry ], [ %n, %body ]
  %by = shl i64 %i, 3
  %s = lshr i64 %b, %by
  %c = trunc i64 %s to i8
  %p = getelementptr inbounds i8, ptr %y, i64 %i
  store i8 %c, ptr %p, align 1
  %n = add i64 %i, 1
  %e = icmp eq i64 %n, 8
  br i1 %e, label %end, label %body

end:
  ret void
}

define void @derivatives(ptr %x, ptr %dx, ptr %y, ptr %dy) {
entry:
  call void (...) @__enzyme_autodiff(ptr @loads, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  call void (...) @__enzyme_autodiff(ptr @stores, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  call void (...) @__enzyme_autodiff(ptr @loop, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

declare void @__enzyme_autodiff(...)

; LOADS: Enzyme cannot follow a floating-point number that is copied in parts: it is loaded in parts
; LOADS-NEXT: at:  %v = bitcast i64 %b to double
; STORES: Enzyme cannot follow a floating-point number that is copied in parts: it is stored in parts
; STORES-NEXT: at:  store i32 %l, ptr %hp, align 4
; LOOP: Enzyme cannot follow a floating-point number that is copied in parts: it is stored in parts
; LOOP-NEXT: at:  store i8 %c, ptr %p, align 1
