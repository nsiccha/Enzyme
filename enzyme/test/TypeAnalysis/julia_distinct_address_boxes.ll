; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=choose -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=same -S -o /dev/null | FileCheck %s --check-prefix=SAME; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=unknown -S -o /dev/null | FileCheck %s --check-prefix=UNKNOWN; fi
;
; Julia's JIT embeds concrete type-object addresses in allocation calls. The
; objects below have incompatible layouts, just like boxes tagged by globals
; in julia_distinct_boxes.ll. A use of the joined pointer on the integer arm
; must not propagate that layout into the floating-point box.
target datalayout = "e-p:64:64-p10:64:64-p11:64:64"

declare noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr, i64, ptr addrspace(10))
declare void @use_float(ptr addrspace(10) "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @use_integer(ptr addrspace(10) "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")

define void @choose(i1 %cond) {
entry:
  br i1 %cond, label %left, label %right
left:
  %a = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) addrspacecast (ptr inttoptr (i64 4096 to ptr) to ptr addrspace(10)))
  call void @use_float(ptr addrspace(10) %a)
  br label %join
right:
  %b = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) inttoptr (i64 8192 to ptr addrspace(10)))
  call void @use_integer(ptr addrspace(10) %b)
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %a, %left ], [ %b, %right ]
  br i1 %cond, label %end, label %read_node
read_node:
  call void @use_integer(ptr addrspace(10) %obj)
  br label %end
end:
  ret void
}

; CHECK: %a = call {{.*}}: {[-1]:Pointer, [-1,-1]:Float@double}
; CHECK: %b = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; CHECK: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Integer}

; The same address written through different casts is still the same tag.
; Preserve propagation from the join to both allocations in this case.
define void @same(i1 %cond) {
entry:
  br i1 %cond, label %left, label %right
left:
  %a = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) addrspacecast (ptr inttoptr (i64 4096 to ptr) to ptr addrspace(10)))
  br label %join
right:
  %b = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) inttoptr (i64 4096 to ptr addrspace(10)))
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %a, %left ], [ %b, %right ]
  call void @use_integer(ptr addrspace(10) %obj)
  ret void
}

; SAME: %a = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; SAME: %b = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; SAME: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Integer}

; Dynamic tags do not establish that the layouts differ.
define void @unknown(i1 %cond, ptr addrspace(10) %tag1, ptr addrspace(10) %tag2) {
entry:
  br i1 %cond, label %left, label %right
left:
  %a = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) %tag1)
  br label %join
right:
  %b = call noalias ptr addrspace(10) @julia.gc_alloc_obj(ptr null, i64 8, ptr addrspace(10) %tag2)
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %a, %left ], [ %b, %right ]
  call void @use_integer(ptr addrspace(10) %obj)
  ret void
}

; UNKNOWN: %a = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; UNKNOWN: %b = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; UNKNOWN: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
