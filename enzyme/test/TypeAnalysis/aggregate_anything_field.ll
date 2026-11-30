; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=lengthuse -S -o /dev/null | FileCheck %s --check-prefix=USE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=nullbase -S -o /dev/null | FileCheck %s --check-prefix=NULL; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=stored -S -o /dev/null | FileCheck %s --check-prefix=STORED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=returned -S -o /dev/null | FileCheck %s --check-prefix=RETURNED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=scalaruse -S -o /dev/null | FileCheck %s --check-prefix=SCALAR; fi

; An integer 0 may be a null pointer or the bits of 0.0, so type analysis types
; a literal 0 Anything, and Anything absorbs every later fact. When a caller
; passes a literal 0 length and the callee returns it in an aggregate, as a
; container factory returns { data, length }, the length field comes back
; Anything. An integer return already becomes Integer when every use of it
; must remain an integer; an integer field of an aggregate return does too,
; when the aggregate is only taken apart. For a value that crosses a call, the
; index of a GEP without inbounds counts as an integer use when the GEP's base
; is an object: LLVM drops inbounds when it hoists the data - 1 of a 1-based
; read.

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define { ptr, i64 } @pair(ptr %data, i64 %len) noinline {
entry:
  %r0 = insertvalue { ptr, i64 } poison, ptr %data, 0
  %r1 = insertvalue { ptr, i64 } %r0, i64 %len, 1
  ret { ptr, i64 } %r1
}

; The length is compared, reduced and used as the index of a GEP without
; inbounds, as LLVM emits for a 1-based read through a hoisted data - 1.
define double @lengthuse(ptr %x) {
entry:
  %a = call { ptr, i64 } @pair(ptr %x, i64 0)
  %data = extractvalue { ptr, i64 } %a, 0
  %len = extractvalue { ptr, i64 } %a, 1
  %empty = icmp eq i64 %len, 0
  %base = getelementptr i8, ptr %data, i64 -8
  %idx = sub i64 %len, 2
  %e = getelementptr double, ptr %base, i64 %idx
  %v = load double, ptr %e
  %r = select i1 %empty, double 0.000000e+00, double %v
  ret double %r
}

; USE: lengthuse
; USE: %len = extractvalue { ptr, i64 } %a, 1: {[-1]:Integer}
; USE: %idx = sub i64 %len, 2: {[-1]:Integer}

; An index of a GEP from null is the address itself: the length stays Anything.
define double @nullbase(ptr %x) {
entry:
  %a = call { ptr, i64 } @pair(ptr %x, i64 0)
  %len = extractvalue { ptr, i64 } %a, 1
  %e = getelementptr i8, ptr null, i64 %len
  %v = load double, ptr %e
  ret double %v
}

; NULL: nullbase
; NULL: %len = extractvalue { ptr, i64 } %a, 1: {[-1]:Anything}

; The aggregate is also stored whole, so its length field may be read back
; as anything: it stays Anything.
define void @stored(ptr %x, ptr %out) {
entry:
  %a = call { ptr, i64 } @pair(ptr %x, i64 0)
  store { ptr, i64 } %a, ptr %out
  %len = extractvalue { ptr, i64 } %a, 1
  %cmp = icmp eq i64 %len, 0
  ret void
}

; STORED: stored
; STORED: %len = extractvalue { ptr, i64 } %a, 1: {[-1]:Anything}

; A returned length is typed by the callers: it stays Anything here.
define i64 @returned(ptr %x) {
entry:
  %a = call { ptr, i64 } @pair(ptr %x, i64 0)
  %len = extractvalue { ptr, i64 } %a, 1
  ret i64 %len
}

; RETURNED: returned
; RETURNED: %len = extractvalue { ptr, i64 } %a, 1: {[-1]:Anything}

; The same check for an integer return.
define i64 @count(i64 %n) noinline {
entry:
  ret i64 %n
}

define double @scalaruse(ptr %x) {
entry:
  %len = call i64 @count(i64 0)
  %base = getelementptr i8, ptr %x, i64 -8
  %idx = sub i64 %len, 2
  %e = getelementptr double, ptr %base, i64 %idx
  %v = load double, ptr %e
  ret double %v
}

; SCALAR: scalaruse
; SCALAR: %len = call i64 @count(i64 0): {[-1]:Integer}
; SCALAR: %idx = sub i64 %len, 2: {[-1]:Integer}
