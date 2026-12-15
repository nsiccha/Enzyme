; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fill_slot -S -o /dev/null | FileCheck %s; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fill_result -S -o /dev/null | FileCheck %s --check-prefix=RESULT; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fill_argument -S -o /dev/null | FileCheck %s --check-prefix=ARGUMENT; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=fill_maybe -S -o /dev/null | FileCheck %s --check-prefix=MAYBE; fi
; RUN: if [ %llvmver -lt 17 ]; then %opt < %s %newLoadEnzyme -passes="print-type-analysis" -type-analysis-func=two_arms -S -o /dev/null | FileCheck %s --check-prefix=TWOARMS; fi
;
; fill!(x, 0) on the array behind a Julia union becomes a memset of the data
; pointer that a type-dispatch arm reads through its own cast of the object. A
; cast in such an arm must not pass the arm's layout back to the object, whose
; other arms can have another one. What was declared where the object is
; defined holds on every arm, such as the layout Julia 1.10 shares between
; Vector{Float64} and Matrix{Float64}. When no other arm uses the object's
; memory, as for a Union{Nothing, Matrix{Float64}}, all that is known of the
; object holds on its arm too.
declare {} addrspace(10)* @julia.typeof({} addrspace(10)*)
declare {}* @julia.pointer_from_objref({} addrspace(11)*)
declare void @llvm.memset.p13i8.i64(i8 addrspace(13)*, i8, i64, i1)
declare void @use_flags(i8 addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,16]:Integer}")

define void @fill_slot({} addrspace(10)* addrspace(11)* %slot) {
entry:
  %obj = load atomic {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %slot unordered, align 8, !enzyme_type !0
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %tag = ptrtoint {}* %address to i64
  switch i64 %tag, label %end [ i64 4096, label %matrix
                              i64 8192, label %other ]
matrix:
  %header = addrspacecast {} addrspace(10)* %obj to { i8 addrspace(13)*, i64 } addrspace(11)*
  %lengthptr = getelementptr inbounds { i8 addrspace(13)*, i64 }, { i8 addrspace(13)*, i64 } addrspace(11)* %header, i64 0, i32 1
  %length = load i64, i64 addrspace(11)* %lengthptr, align 8
  %bytes = shl nuw i64 %length, 3
  %dataptr = addrspacecast {} addrspace(10)* %obj to i8 addrspace(13)* addrspace(11)*
  %data = load i8 addrspace(13)*, i8 addrspace(13)* addrspace(11)* %dataptr, align 8
  call void @llvm.memset.p13i8.i64(i8 addrspace(13)* align 8 %data, i8 0, i64 %bytes, i1 false)
  br label %end
other:
  %raw = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_flags(i8 addrspace(10)* %raw)
  br label %end
end:
  ret void
}

; Both arms use the object's memory. Its declared layout reaches the matrix
; arm's casts and the memset's pointer.
; CHECK: %obj = load atomic {{.*}}: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer}
; CHECK: %length = load i64{{.*}}: {[-1]:Integer}
; CHECK: %dataptr = addrspacecast {{.*}}: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer
; CHECK: %data = load {{.*}}: {[-1]:Pointer, [-1,-1]:Float@double}
; What the other arm's use says about its object stays on that arm: %obj above
; has no entry at offset 16.
; CHECK: %raw = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double, [-1,8]:Integer, [-1,9]:Integer, [-1,10]:Integer, [-1,11]:Integer, [-1,12]:Integer, [-1,13]:Integer, [-1,14]:Integer, [-1,15]:Integer, [-1,16]:Integer}

declare "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}" {} addrspace(10)* @make_array()

; The same for an object a call returns with a declared type.
define void @fill_result(i64 %bytes) {
entry:
  %obj = call {} addrspace(10)* @make_array()
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %isarray = icmp eq {}* %address, inttoptr (i64 4096 to {}*)
  br i1 %isarray, label %array, label %other
array:
  %dataptr = addrspacecast {} addrspace(10)* %obj to i8 addrspace(13)* addrspace(11)*
  %data = load i8 addrspace(13)*, i8 addrspace(13)* addrspace(11)* %dataptr, align 8
  call void @llvm.memset.p13i8.i64(i8 addrspace(13)* align 8 %data, i8 0, i64 %bytes, i1 false)
  br label %end
other:
  %raw = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_flags(i8 addrspace(10)* %raw)
  br label %end
end:
  ret void
}

; RESULT: %data = load {{.*}}: {[-1]:Pointer, [-1,-1]:Float@double}

; And for an argument whose parameter declares its type.
define void @fill_argument({} addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Pointer, [-1,0,-1]:Float@double}" %obj, i64 %bytes) {
entry:
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %tag = ptrtoint {}* %address to i64
  switch i64 %tag, label %end [ i64 4096, label %array
                              i64 8192, label %other ]
array:
  %dataptr = addrspacecast {} addrspace(10)* %obj to i8 addrspace(13)* addrspace(11)*
  %data = load i8 addrspace(13)*, i8 addrspace(13)* addrspace(11)* %dataptr, align 8
  call void @llvm.memset.p13i8.i64(i8 addrspace(13)* align 8 %data, i8 0, i64 %bytes, i1 false)
  br label %end
other:
  %raw = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_flags(i8 addrspace(10)* %raw)
  br label %end
end:
  ret void
}

; ARGUMENT: %data = load {{.*}}: {[-1]:Pointer, [-1,-1]:Float@double}

; A Union{Nothing, Matrix{Float64}} read from a slot without a declaration: the
; nothing arm makes a new matrix, the matrix arm refills the one it has, and
; the code after the arms writes floats into the result. That layout reaches
; the object through the join, and as no other arm uses the object's memory,
; from the object the matrix arm.
define void @fill_maybe({} addrspace(10)* addrspace(11)* %slot, i64 %bytes) {
entry:
  %obj = load atomic {} addrspace(10)*, {} addrspace(10)* addrspace(11)* %slot unordered, align 8
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %tag = ptrtoint {}* %address to i64
  switch i64 %tag, label %end [ i64 4096, label %nothing
                              i64 8192, label %matrix ]
nothing:
  %fresh = call {} addrspace(10)* @make_array()
  br label %end
matrix:
  %dataptr = addrspacecast {} addrspace(10)* %obj to i8 addrspace(13)* addrspace(11)*
  %data = load i8 addrspace(13)*, i8 addrspace(13)* addrspace(11)* %dataptr, align 8
  call void @llvm.memset.p13i8.i64(i8 addrspace(13)* align 8 %data, i8 0, i64 %bytes, i1 false)
  br label %end
end:
  %result = phi {} addrspace(10)* [ %obj, %entry ], [ %fresh, %nothing ], [ %obj, %matrix ]
  store atomic {} addrspace(10)* %result, {} addrspace(10)* addrspace(11)* %slot release, align 8
  %resultptr = addrspacecast {} addrspace(10)* %result to double addrspace(13)* addrspace(11)*
  %resultdata = load double addrspace(13)*, double addrspace(13)* addrspace(11)* %resultptr, align 8
  store double 1.0, double addrspace(13)* %resultdata, align 8
  ret void
}

; MAYBE: %obj = load atomic {{.*}}: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; MAYBE: %dataptr = addrspacecast {{.*}}: {[-1]:Pointer, [-1,0]:Pointer, [-1,0,0]:Float@double}
; MAYBE: %data = load {{.*}}: {[-1]:Pointer, [-1,0]:Float@double}

; A layout that one arm's direct use gives the object is that arm's. When the
; other arm uses the object's memory too, it reaches neither the other arm's
; cast nor, through it, the object.
declare void @use_float_box({} addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Float@double}")
declare void @use_integer(i8 addrspace(10)* "enzyme_type"="{[-1]:Pointer, [-1,0]:Integer}")
define void @two_arms({} addrspace(10)* %obj) {
entry:
  %type = call {} addrspace(10)* @julia.typeof({} addrspace(10)* %obj)
  %derived = addrspacecast {} addrspace(10)* %type to {} addrspace(11)*
  %address = call {}* @julia.pointer_from_objref({} addrspace(11)* %derived)
  %tag = ptrtoint {}* %address to i64
  switch i64 %tag, label %end [ i64 4096, label %floats
                              i64 8192, label %integers ]
floats:
  call void @use_float_box({} addrspace(10)* %obj)
  br label %end
integers:
  %b = bitcast {} addrspace(10)* %obj to i8 addrspace(10)*
  call void @use_integer(i8 addrspace(10)* %b)
  br label %end
end:
  ret void
}

; TWOARMS: {} addrspace(10)* %obj: {[-1]:Pointer, [-1,0]:Float@double}
; TWOARMS: %b = bitcast {{.*}}: {[-1]:Pointer, [-1,0]:Integer}

!0 = !{!"Unknown", i32 -1, !1}
!1 = !{!"Pointer", i32 0, !2, i32 8, !4, i32 9, !4, i32 10, !4, i32 11, !4, i32 12, !4, i32 13, !4, i32 14, !4, i32 15, !4}
!2 = !{!"Pointer", i32 -1, !3}
!3 = !{!"Float@double"}
!4 = !{!"Integer"}
