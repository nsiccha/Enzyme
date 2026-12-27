; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme-preopt=false -enzyme -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s

; Julia 1.10 copies an array of structs that hold references like this, if there is
; something to copy. The call to @copy runs together with its reverse, in the reverse
; pass. The ends of the regions around it do not read the copied memory, so they stay in
; the forward pass. Moving them needed the tokens of their starts in the reverse pass, and
; Enzyme crashed when it cached a token.

declare token @llvm.julia.gc_preserve_begin(...) #0

declare void @llvm.julia.gc_preserve_end(token) #0

declare void @__enzyme_autodiff(...)

define internal void @copy({} addrspace(10)* %dst, {} addrspace(10)* %src) noinline {
entry:
  %tok = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %dst)
  %d = bitcast {} addrspace(10)* %dst to double addrspace(10)*
  %s = bitcast {} addrspace(10)* %src to double addrspace(10)*
  %v = load double, double addrspace(10)* %s, align 8
  store double %v, double addrspace(10)* %d, align 8
  call void @llvm.julia.gc_preserve_end(token %tok)
  ret void
}

define void @f({} addrspace(10)* %dst, {} addrspace(10)* %src, i64 %n) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %end, label %some

some:
  %tdst = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %dst)
  %tsrc = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %src)
  call void @copy({} addrspace(10)* %dst, {} addrspace(10)* %src)
  call void @llvm.julia.gc_preserve_end(token %tsrc)
  call void @llvm.julia.gc_preserve_end(token %tdst)
  br label %end

end:
  ret void
}

define void @test({} addrspace(10)* %dst, {} addrspace(10)* %ddst, {} addrspace(10)* %src, {} addrspace(10)* %dsrc, i64 %n) {
entry:
  call void (...) @__enzyme_autodiff(void ({} addrspace(10)*, {} addrspace(10)*, i64)* @f, metadata !"enzyme_dup", {} addrspace(10)* %dst, {} addrspace(10)* %ddst, metadata !"enzyme_dup", {} addrspace(10)* %src, {} addrspace(10)* %dsrc, i64 %n)
  ret void
}

attributes #0 = { inaccessiblememonly nofree "enzyme_ReadOnlyOrThrow" "enzyme_inactive" "enzyme_no_escaping_allocation" }

; CHECK: define internal void @diffef(
; CHECK: some:                                             ; preds = %entry
; CHECK-NEXT:   %[[fdst:.+]] = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %dst, {} addrspace(10)* %"dst'")
; CHECK-NEXT:   %[[fsrc:.+]] = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %src, {} addrspace(10)* %"src'")
; CHECK-NEXT:   call void @llvm.julia.gc_preserve_end(token %[[fsrc]])
; CHECK-NEXT:   call void @llvm.julia.gc_preserve_end(token %[[fdst]])
; CHECK-NEXT:   br label %end

; CHECK: invertsome:                                       ; preds = %invertend
; CHECK-NEXT:   %[[rdst:.+]] = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %dst, {} addrspace(10)* %"dst'")
; CHECK-NEXT:   %[[rsrc:.+]] = call token (...) @llvm.julia.gc_preserve_begin({} addrspace(10)* %src, {} addrspace(10)* %"src'")
; CHECK-NEXT:   call void @diffecopy({} addrspace(10)* %dst, {} addrspace(10)* %"dst'", {} addrspace(10)* %src, {} addrspace(10)* %"src'")
; CHECK-NEXT:   call void @llvm.julia.gc_preserve_end(token %[[rsrc]])
; CHECK-NEXT:   call void @llvm.julia.gc_preserve_end(token %[[rdst]])
; CHECK-NEXT:   br label %invertentry
