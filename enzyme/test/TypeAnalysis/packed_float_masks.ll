; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=masked_pairs -S -o /dev/null | FileCheck %s; fi
;
; Whole float lanes retain their type. Partial-bit masks and actual integers
; must not acquire a float type merely because the mask has whole lanes.
declare void @use_pair(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Float@float}")

define void @masked_pairs(ptr "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@float, [-1,4]:Float@float}" %src,
                          i64 %integer,
                          ptr %out) {
  call void @use_pair(ptr %src)
  %pair = load i64, ptr %src, align 4
  %lo = and i64 %pair, 4294967295
  %hi = and i64 -4294967296, %pair
  %partial = and i64 %pair, 4294967294
  %masked_integer = and i64 %integer, 4294967295
  store i64 %lo, ptr %out
  %out1 = getelementptr i64, ptr %out, i64 1
  store i64 %hi, ptr %out1
  %out2 = getelementptr i64, ptr %out, i64 2
  store i64 %partial, ptr %out2
  %out3 = getelementptr i64, ptr %out, i64 3
  store i64 %masked_integer, ptr %out3
  ret void
}

; CHECK: %pair = load i64, ptr %src, align 4: {[-1]:Float@float}
; CHECK: %lo = and i64 %pair, 4294967295: {[-1]:Float@float}
; CHECK: %hi = and i64 -4294967296, %pair: {[-1]:Float@float}
; CHECK: %partial = and i64 %pair, 4294967294: {}
; CHECK: %masked_integer = and i64 %integer, 4294967295: {[-1]:Anything}
