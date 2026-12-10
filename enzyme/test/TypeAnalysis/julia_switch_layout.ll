; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=dispatch -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=unrelated -S -o /dev/null | FileCheck %s --check-prefix=UNRELATED; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=repeated -S -o /dev/null | FileCheck %s --check-prefix=REPEATED; fi
;
; Julia's union split can switch on the integer address of typeof(obj). The
; memcpy source is a bitcast in address space 10 rather than an addrspacecast
; to 11, and must keep the layout of its own dispatch arm.
declare {} addrspace(10)* @julia.typeof({} addrspace(10)*)
declare {}* @julia.pointer_from_objref({} addrspace(11)*)
declare void @use_float(i8 addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @use_integer(i8 addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")

define void @dispatch({} addrspace(10)* %obj) {
entry:
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %tag = ptrtoint {}* %address to i64
  switch i64 %tag, label %end [ i64 4096, label %floats
                              i64 8192, label %integers ]
floats:
  %a = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_float(i8 addrspace(10)* %a)
  br label %end
integers:
  %b = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_integer(i8 addrspace(10)* %b)
  br label %end
end:
  ret void
}

; CHECK: %a = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}
; CHECK: %b = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Integer}

; A switch controlled by another value does not narrow this object's type.
declare void @use_box({} addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @observe({} addrspace(10)*)
declare void @use_pointer(i8 addrspace(10)*)
define void @unrelated({} addrspace(10)* %obj, i64 %condition) {
entry:
  call void @use_box({} addrspace(10)* %obj)
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  call void @observe({} addrspace(10)* %type)
  switch i64 %condition, label %end [ i64 4096, label %visit ]
visit:
  %a = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_pointer(i8 addrspace(10)* %a)
  br label %end
end:
  ret void
}

; UNRELATED: %a = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}

; The same typeof result can control another branch after its first arms join.
define void @repeated({} addrspace(10)* %obj) {
entry:
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %isfloat = icmp eq {}* %address, inttoptr (i64 4096 to {}*)
  br i1 %isfloat, label %floats, label %join
floats:
  %a = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_float(i8 addrspace(10)* %a)
  br label %join
join:
  br i1 %isfloat, label %end, label %integers
integers:
  %b = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_integer(i8 addrspace(10)* %b)
  br label %end
end:
  ret void
}

; REPEATED: %a = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}
; REPEATED: %b = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Integer}
