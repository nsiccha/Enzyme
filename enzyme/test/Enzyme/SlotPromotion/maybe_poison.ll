; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -opaque-pointers -passes="enzyme-promote-slots" -S | FileCheck %s --check-prefix=LEFT; fi
; RUN: if [ %llvmver -ge 17 ] && [ %llvmver -lt 19 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s --check-prefix=LEFT; fi
; RUN: if [ %llvmver -ge 19 ]; then %opt < %s %newLoadEnzyme -passes="enzyme-promote-slots" -S | FileCheck %s --check-prefix=MERGED; fi

; The only store of the slot is of an argument that may be poison, and does not
; dominate the load. LLVM 18 and earlier let the load read the argument, so the
; slot is left for LLVM. LLVM 20 merges it with undef, by its slow path, so the
; slot is promoted here, with the merges.

define double @argument(i1 %c, i1 %d, double %p) {
entry:
  %slot = alloca double, align 8
  br label %loop

loop:
  %res = load double, ptr %slot, align 8
  br i1 %c, label %a, label %latch

a:
  store double %p, ptr %slot, align 8
  br label %latch

latch:
  br i1 %d, label %loop, label %done

done:
  ret double %res
}

; LEFT: %slot = alloca
; LEFT-NOT: phi

; MERGED-NOT: alloca
; MERGED: loop:
; MERGED-NEXT: phi double
; MERGED: latch:
; MERGED-NEXT: phi double
; MERGED: ret double
