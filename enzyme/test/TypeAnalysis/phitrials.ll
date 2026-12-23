; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -print-type-analysis -type-analysis-func=f -o /dev/null | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=f -S -o /dev/null | FileCheck %s

; Only a trial that assumes an integer can type the products, which start from a
; constant or a product and are stored. The second one starts from the end of
; the first, so its trial needs what the first trial found. The third PHI also
; takes loaded values of unknown type, so its trial proves nothing, and must
; leave nothing behind.

define void @f(i64* %out, i64* %in) {
entry:
  br label %first

first:
  %i = phi i64 [ 1, %entry ], [ %i.next, %first ]
  %p = phi i64 [ 1, %entry ], [ %p.next, %first ]
  %p.next = mul nsw i64 %p, %i
  %i.next = add nuw nsw i64 %i, 1
  %i.done = icmp eq i64 %i.next, 9
  br i1 %i.done, label %second, label %first

second:
  %j = phi i64 [ 1, %first ], [ %j.next, %second ]
  %q = phi i64 [ %p.next, %first ], [ %q.next, %second ]
  %q.next = mul nsw i64 %q, %j
  %j.next = add nuw nsw i64 %j, 1
  %j.done = icmp eq i64 %j.next, 9
  br i1 %j.done, label %third, label %second

third:
  %k = phi i64 [ 1, %second ], [ %k.next, %third ]
  %u = phi i64 [ %q.next, %second ], [ %u.next, %third ]
  %in.k = getelementptr inbounds i64, i64* %in, i64 %k
  %u.next = load i64, i64* %in.k, align 8
  %k.next = add nuw nsw i64 %k, 1
  %k.done = icmp eq i64 %k.next, 9
  br i1 %k.done, label %exit, label %third

exit:
  store i64 %q.next, i64* %out, align 8
  %out.u = getelementptr inbounds i64, i64* %out, i64 1
  store i64 %u, i64* %out.u, align 8
  ret void
}

; CHECK: {{^}}first{{ *$}}
; CHECK-NEXT:   %i = phi i64 [ 1, %entry ], [ %i.next, %first ]: {[-1]:Integer}
; CHECK-NEXT:   %p = phi i64 [ 1, %entry ], [ %p.next, %first ]: {[-1]:Integer}
; CHECK-NEXT:   %p.next = mul nsw i64 %p, %i: {[-1]:Integer}
; CHECK: {{^}}second{{ *$}}
; CHECK-NEXT:   %j = phi i64 [ 1, %first ], [ %j.next, %second ]: {[-1]:Integer}
; CHECK-NEXT:   %q = phi i64 [ %p.next, %first ], [ %q.next, %second ]: {[-1]:Integer}
; CHECK-NEXT:   %q.next = mul nsw i64 %q, %j: {[-1]:Integer}
; CHECK: {{^}}third{{ *$}}
; CHECK-NEXT:   %k = phi i64 [ 1, %second ], [ %k.next, %third ]: {[-1]:Integer}
; CHECK-NEXT:   %u = phi i64 [ %q.next, %second ], [ %u.next, %third ]: {}
; CHECK-NEXT:   %in.k = getelementptr inbounds i64, i64* %in, i64 %k: {[-1]:Pointer}
; CHECK-NEXT:   %u.next = load i64, i64* %in.k, align 8: {}
