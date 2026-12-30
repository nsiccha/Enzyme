; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=address_only -S -o /dev/null | FileCheck %s --check-prefix=ADDRESS; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=checked_key -S -o /dev/null | FileCheck %s --check-prefix=KEY; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=checked_key_call -S -o /dev/null | FileCheck %s --check-prefix=CALL; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=live_call -S -o /dev/null | FileCheck %s --check-prefix=LIVE; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=roundtrip -S -o /dev/null | FileCheck %s --check-prefix=ROUNDTRIP; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=escaped -S -o /dev/null | FileCheck %s --check-prefix=ESCAPED; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=returned -S -o /dev/null | FileCheck %s --check-prefix=RETURNED; fi

target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"

; Integer storage and overflow checks consume the address, not the pointee.
; The integer type of the stored address must not flow back into %p.
define i1 @address_only(ptr %p, ptr %out, i64 %size) {
entry:
  store double 2.0, ptr %p
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out, !tbaa !0
  %remaining = xor i64 %address, -1
  %overflow = icmp ugt i64 %size, %remaining
  ret i1 %overflow
}

; ADDRESS: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; ADDRESS: %address = ptrtoint ptr %p to i64: {[-1]:Integer}
; ADDRESS: %remaining = xor i64 %address, -1: {[-1]:Integer}

declare void @report(i64)

; A failed lookup reports the key on a path that cannot return. Its opaque
; use there must not invalidate the integer proof on the returning path.
define i1 @checked_key(ptr %p, ptr %out, i1 %bad, i1 %hit, i64 %id) {
entry:
  store double 2.0, ptr %p
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out, !tbaa !0
  br i1 %bad, label %error, label %ok

error:
  call void @report(i64 %address)
  unreachable

ok:
  %choice = select i1 %hit, i64 %id, i64 %address
  %check = icmp eq i64 %choice, 3
  ret i1 %check
}

; KEY: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; KEY: %address = ptrtoint ptr %p to i64: {[-1]:Integer}
; KEY: %choice = select i1 %hit, i64 %id, i64 %address: {[-1]:Integer}

; The same lookup in a function of its own: the failure path of the callee
; must not make its integer argument an escape in the caller either.
define i1 @lookup(i64 %key, i1 %bad, i1 %hit, i64 %id) noinline {
entry:
  br i1 %bad, label %error, label %ok

error:
  call void @report(i64 %key)
  unreachable

ok:
  %choice = select i1 %hit, i64 %id, i64 %key
  %check = icmp eq i64 %choice, 3
  ret i1 %check
}

define i1 @checked_key_call(ptr %p, ptr %out, i1 %bad, i1 %hit, i64 %id) {
entry:
  store double 2.0, ptr %p
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out, !tbaa !0
  %check = call i1 @lookup(i64 %address, i1 %bad, i1 %hit, i64 %id)
  ret i1 %check
}

; CALL: ptr %p: {[-1]:Pointer, [-1,0]:Float@double}
; CALL: %address = ptrtoint ptr %p to i64: {[-1]:Integer}

; On a returning path the same opaque call must still prevent inferring
; Integer for a word whose representation is otherwise unconstrained.
define void @live_call(i1 %flag) {
entry:
  %word = zext i1 %flag to i64
  call void @report(i64 %word)
  ret void
}

; LIVE: %word = zext i1 %flag to i64: {[-1]:Anything}

; Reconstituting a pointer still propagates its pointee's layout through i64.
define double @roundtrip(ptr %p) {
entry:
  %address = ptrtoint ptr %p to i64
  %next = add i64 %address, 8
  %q = inttoptr i64 %next to ptr
  %value = load double, ptr %q
  ret double %value
}

; ROUNDTRIP: %address = ptrtoint ptr %p to i64: {[-1]:Pointer
; ROUNDTRIP: %next = add i64 %address, 8: {[-1]:Pointer
; ROUNDTRIP: %q = inttoptr i64 %next to ptr: {[-1]:Pointer, [-1,0]:Float@double}

; Unknown storage may later supply a pointer: do not classify it as integer.
define void @escaped(ptr %p, ptr %out) {
entry:
  store double 2.0, ptr %p
  %address = ptrtoint ptr %p to i64
  store i64 %address, ptr %out
  ret void
}

; ESCAPED: %address = ptrtoint ptr %p to i64: {[-1]:Pointer, [-1,0]:Float@double}

; Returning the address likewise leaves its eventual use to the caller.
; Analyze through a pointer-returning caller: the type-analysis printer seeds
; a top-level i64 return as Integer, irrespective of how a caller uses it.
define i64 @return_address(ptr %p) noinline {
entry:
  store double 2.0, ptr %p
  %address = ptrtoint ptr %p to i64
  ret i64 %address
}

define ptr @returned(ptr %p) {
entry:
  %address = call i64 @return_address(ptr %p)
  %q = inttoptr i64 %address to ptr
  ret ptr %q
}

; RETURNED: %address = ptrtoint ptr %p to i64: {[-1]:Pointer, [-1,0]:Float@double}

!0 = !{!1, !1, i64 0}
!1 = !{!"long", !2, i64 0}
!2 = !{!"omnipotent char", !3, i64 0}
!3 = !{!"Simple C++ TBAA"}
