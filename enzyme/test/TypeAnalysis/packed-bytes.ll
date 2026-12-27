; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=pack -S -o /dev/null | FileCheck %s; fi

; Each byte of an integer packed from a float and an int has the type that it has
; in the half it comes from.

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"

define double @pack(float %f, i32 %n) {
entry:
  %b = bitcast float %f to i32
  %z = zext i32 %b to i64
  %nz = zext i32 %n to i64
  %s = shl i64 %nz, 32
  ; the number in the low half, and in the high half
  %low = or i64 %s, %z
  %zs = shl i64 %z, 32
  %high = or i64 %zs, %nz
  ; the int and the number taken out again
  %lown = lshr i64 %low, 32
  %lownt = trunc i64 %lown to i32
  %lowf = trunc i64 %low to i32
  %highf = lshr i64 %high, 32
  %highft = trunc i64 %highf to i32
  %highn = trunc i64 %high to i32
  ; two bytes of the number are neither a number nor an integer
  %part = lshr i64 %low, 16
  ; both halves alike, and bits of both in one byte: as before
  %two = or i64 %zs, %z
  %n4 = shl i64 %nz, 28
  %mixed = or i64 %n4, %z
  %nd = sitofp i32 %n to double
  ret double %nd
}

; CHECK: %z = zext i32 %b to i64: {[-1]:Float@float}
; CHECK: %low = or i64 %s, %z: {[0]:Float@float, [4]:Integer, [5]:Integer, [6]:Integer, [7]:Integer}
; CHECK: %high = or i64 %zs, %nz: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Float@float}
; CHECK: %lown = lshr i64 %low, 32: {[0]:Integer, [1]:Integer, [2]:Integer, [3]:Integer, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; CHECK: %lownt = trunc i64 %lown to i32: {[-1]:Integer}
; CHECK: %lowf = trunc i64 %low to i32: {[-1]:Float@float}
; CHECK: %highf = lshr i64 %high, 32: {[0]:Float@float, [4]:Anything, [5]:Anything, [6]:Anything, [7]:Anything}
; CHECK: %highft = trunc i64 %highf to i32: {[-1]:Float@float}
; CHECK: %highn = trunc i64 %high to i32: {[-1]:Integer}
; CHECK: %part = lshr i64 %low, 16: {[2]:Integer, [3]:Integer, [4]:Integer, [5]:Integer, [6]:Anything, [7]:Anything}
; CHECK: %two = or i64 %zs, %z: {[-1]:Float@float}
; CHECK: %mixed = or i64 %n4, %z: {}
