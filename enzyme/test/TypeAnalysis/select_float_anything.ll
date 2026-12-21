; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=relu -o /dev/null | FileCheck %s --check-prefix=RELU; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=relu -S -o /dev/null | FileCheck %s --check-prefix=RELU
; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %OPloadEnzyme -print-type-analysis -type-analysis-func=ifelse -o /dev/null | FileCheck %s --check-prefix=IFELSE; fi
; RUN: %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=ifelse -S -o /dev/null | FileCheck %s --check-prefix=IFELSE

; Julia's IEEE max(x - y, 0.0) selects on the sign bit of x - y instead of
; comparing it with 0.0, then keeps x - y when it is NaN. The constant 0.0 may
; be anything, so a join that only intersects the arms loses the float type of
; both selects, and the store into memory of unknown type cannot be typed
; either. A phi of the same values keeps the float type; the select does too.
define void @relu(double %x, double %y, ptr %out) {
entry:
  %d = fsub double %x, %y
  %bits = bitcast double %d to i64
  %pos = icmp sgt i64 %bits, -1
  %m = select i1 %pos, double %d, double 0.000000e+00
  %ord = fcmp ord double %d, 0.000000e+00
  %r = select i1 %ord, double %m, double %d
  store double %r, ptr %out, align 8
  ret void
}

; RELU: ptr %out: {[-1]:Pointer, [-1,0]:Float@double}
; RELU: %d = fsub double %x, %y: {[-1]:Float@double}
; RELU-NEXT: %bits = bitcast double %d to i64: {[-1]:Float@double}
; RELU-NEXT: %pos = icmp sgt i64 %bits, -1: {[-1]:Integer}
; RELU-NEXT: %m = select i1 %pos, double %d, double 0.000000e+00: {[-1]:Float@double}
; RELU-NEXT: %ord = fcmp ord double %d, 0.000000e+00: {[-1]:Integer}
; RELU-NEXT: %r = select i1 %ord, double %m, double %d: {[-1]:Float@double}
; RELU-NEXT: store double %r, ptr %out, align 8: {}

; The constant may be either arm, and an all-zero vector joins the same way.
define void @ifelse(i1 %c, <2 x i1> %vc, double %x, <2 x double> %v, ptr %out, ptr %vout) {
entry:
  %s = select i1 %c, double 0.000000e+00, double %x
  store double %s, ptr %out, align 8
  %vs = select <2 x i1> %vc, <2 x double> %v, <2 x double> zeroinitializer
  store <2 x double> %vs, ptr %vout, align 16
  ret void
}

; IFELSE: ptr %out: {[-1]:Pointer, [-1,0]:Float@double}
; IFELSE-NEXT: ptr %vout: {[-1]:Pointer, [-1,0]:Float@double, [-1,8]:Float@double}
; IFELSE: %s = select i1 %c, double 0.000000e+00, double %x: {[-1]:Float@double}
; IFELSE: %vs = select <2 x i1> %vc, <2 x double> %v, <2 x double> zeroinitializer: {[-1]:Float@double}
