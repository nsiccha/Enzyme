; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=widen -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=distinct -S -o /dev/null | FileCheck %s --check-prefix=DISTINCT; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="print-type-analysis" -type-analysis-func=same -S -o /dev/null | FileCheck %s --check-prefix=SAME; fi
;
; After Julia widens small integers in a reduction, only the unchanged
; object can reach the floating-point read. The integer boxes come from
; runtime helpers, not julia.gc_alloc_obj.
declare ptr addrspace(10) @ijl_box_int64(i64)
declare ptr addrspace(10) @jl_box_uint64(i64)
declare ptr addrspace(10) @jl_box_float64(double)
declare ptr addrspace(10) @dynamic()
declare void @read_float(ptr addrspace(10) "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @read_integer(ptr addrspace(10) "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")

define void @widen(i1 %isint, i64 %i) {
entry:
  %x = call ptr addrspace(10) @dynamic()
  br i1 %isint, label %integer, label %join
integer:
  %box = call "enzyme_type"="{[-1]:Pointer, [-1,-1]:Integer}" ptr addrspace(10) @ijl_box_int64(i64 %i)
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %box, %integer ], [ %x, %entry ]
  br i1 %isint, label %end, label %read
read:
  call void @read_float(ptr addrspace(10) %obj)
  br label %end
end:
  ret void
}

; CHECK: %box = call {{.*}}: {[-1]:Pointer, [-1,-1]:Integer}
; CHECK: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}

; Constructors can be known on both branches.
define void @distinct(i1 %isint, i64 %i, double %d) {
entry:
  br i1 %isint, label %integer, label %float
integer:
  %a = call "enzyme_type"="{[-1]:Pointer, [-1,-1]:Integer}" ptr addrspace(10) @jl_box_uint64(i64 %i)
  br label %join
float:
  %b = call ptr addrspace(10) @jl_box_float64(double %d)
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %a, %integer ], [ %b, %float ]
  br i1 %isint, label %end, label %read
read:
  call void @read_float(ptr addrspace(10) %obj)
  br label %end
end:
  ret void
}

; DISTINCT: %a = call {{.*}}: {[-1]:Pointer, [-1,-1]:Integer}
; DISTINCT: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}

; Two calls to the same constructor still share one layout.
define void @same(i1 %cond, i64 %i, i64 %j) {
entry:
  br i1 %cond, label %left, label %right
left:
  %a = call ptr addrspace(10) @jl_box_uint64(i64 %i)
  br label %join
right:
  %b = call ptr addrspace(10) @jl_box_uint64(i64 %j)
  br label %join
join:
  %obj = phi ptr addrspace(10) [ %a, %left ], [ %b, %right ]
  call void @read_integer(ptr addrspace(10) %obj)
  ret void
}

; SAME: %a = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; SAME: %b = call {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
; SAME: %obj = phi {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
