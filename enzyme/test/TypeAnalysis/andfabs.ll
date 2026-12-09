; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=inp -S -o /dev/null | FileCheck %s; fi

; x & 0x7FFFFFFFFFFFFFFF of a double held as an integer is fabs(x). Where the
; result is used as a double (through a bitcast), so is the operand, which
; nothing else may type: a <2 x i64> load as Eigen's packet abs makes, or a
; scalar one. A double operand does not make the result a double: libm masks a
; double's bits this way also to use them as an integer, here stored as a long
; and used as an index. An integer masked the same way stays an integer, and
; another mask is not fabs.

@vec = private unnamed_addr global <2 x i64> zeroinitializer, align 16
@sc = private unnamed_addr global i64 0, align 8
@slot = global i64 0, align 8

define <2 x double> @inp(double %x, ptr %q, i64 %n) {
entry:
  %i = load <2 x i64>, ptr @vec, align 16
  %absi = and <2 x i64> %i, <i64 9223372036854775807, i64 9223372036854775807>
  %res = bitcast <2 x i64> %absi to <2 x double>
  %s = load i64, ptr @sc, align 8
  %abss = and i64 %s, 9223372036854775807
  %ress = bitcast i64 %abss to double
  %y = fadd double %ress, %x
  %cstx = bitcast double %x to i64
  %bits = and i64 %cstx, 9223372036854775807
  store i64 %bits, ptr @slot, align 8, !tbaa !3
  %e = getelementptr inbounds i8, ptr %q, i64 %bits
  %m = and i64 %n, 9223372036854775807
  %g = getelementptr inbounds double, ptr %q, i64 %m
  store double %x, ptr %g, align 8
  %h = and i64 %cstx, 9223372036854775806
  ret <2 x double> %res
}

!0 = !{!"Simple C/C++ TBAA"}
!1 = !{!"omnipotent char", !0, i64 0}
!2 = !{!"long", !1, i64 0}
!3 = !{!2, !2, i64 0}

; CHECK: inp - {[-1]:Float@double} |{[-1]:Float@double}:{} {[-1]:Pointer}:{} {[-1]:Integer}:{}
; CHECK-NEXT: double %x: {[-1]:Float@double}
; CHECK-NEXT: ptr %q: {[-1]:Pointer}
; CHECK-NEXT: i64 %n: {[-1]:Integer}
; CHECK-NEXT: entry
; CHECK-NEXT:   %i = load <2 x i64>, ptr @vec, align 16: {[-1]:Float@double}
; CHECK-NEXT:   %absi = and <2 x i64> %i, {{.*}}: {[-1]:Float@double}
; CHECK-NEXT:   %res = bitcast <2 x i64> %absi to <2 x double>: {[-1]:Float@double}
; CHECK-NEXT:   %s = load i64, ptr @sc, align 8: {[-1]:Float@double}
; CHECK-NEXT:   %abss = and i64 %s, 9223372036854775807: {[-1]:Float@double}
; CHECK-NEXT:   %ress = bitcast i64 %abss to double: {[-1]:Float@double}
; CHECK-NEXT:   %y = fadd double %ress, %x: {[-1]:Float@double}
; CHECK-NEXT:   %cstx = bitcast double %x to i64: {[-1]:Float@double}
; CHECK-NEXT:   %bits = and i64 %cstx, 9223372036854775807: {[-1]:Integer}
; CHECK-NEXT:   store i64 %bits, ptr @slot, align 8, !tbaa !{{[0-9]+}}: {}
; CHECK-NEXT:   %e = getelementptr inbounds i8, ptr %q, i64 %bits: {[-1]:Pointer}
; CHECK-NEXT:   %m = and i64 %n, 9223372036854775807: {[-1]:Integer}
; CHECK-NEXT:   %g = getelementptr inbounds double, ptr %q, i64 %m: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK-NEXT:   store double %x, ptr %g, align 8: {}
; CHECK-NEXT:   %h = and i64 %cstx, 9223372036854775806: {}
; CHECK-NEXT:   ret <2 x double> %res: {}
