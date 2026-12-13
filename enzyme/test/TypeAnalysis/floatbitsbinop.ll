; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-type-analysis -type-analysis-func=samesign -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=samesign -S -o /dev/null | FileCheck %s

; An integer operation on the bits of two floats holds neither float. clang and
; Julia fold signbit(a) == signbit(b) to a sign test of bits(b) ^ bits(a); its
; result, and an and, or or sub of the two, is left untyped instead of being
; refused as an illegal float op float.

define i1 @samesign(double %a, double %b) {
entry:
  %ia = bitcast double %a to i64
  %ib = bitcast double %b to i64
  %x = xor i64 %ib, %ia
  %same = icmp sgt i64 %x, -1
  %and = and i64 %ia, %ib
  %or = or i64 %ia, %ib
  %ulps = sub i64 %ia, %ib
  ret i1 %same
}

; CHECK: samesign - 
; CHECK-NEXT: double %a: {[-1]:Float@double}
; CHECK-NEXT: double %b: {[-1]:Float@double}
; CHECK-NEXT: entry
; CHECK-NEXT:   %ia = bitcast double %a to i64: {[-1]:Float@double}
; CHECK-NEXT:   %ib = bitcast double %b to i64: {[-1]:Float@double}
; CHECK-NEXT:   %x = xor i64 %ib, %ia: {}
; CHECK-NEXT:   %same = icmp sgt i64 %x, -1: {[-1]:Integer}
; CHECK-NEXT:   %and = and i64 %ia, %ib: {}
; CHECK-NEXT:   %or = or i64 %ia, %ib: {}
; CHECK-NEXT:   %ulps = sub i64 %ia, %ib: {}
; CHECK-NEXT:   ret i1 %same: {}
