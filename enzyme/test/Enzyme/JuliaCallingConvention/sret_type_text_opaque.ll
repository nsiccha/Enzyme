; RUN: if [ %llvmver -ge 15 ]; then %opt %OPnewLoadEnzyme -S -passes=enzyme-fixup-julia < %s 2>&1 | FileCheck %s; fi

; sret_type_text.ll with opaque pointers, for an sret that holds a tracked
; pointer: the fixup reads `{ ptr addrspace(10), i64 }` from the attribute and
; finds the one tracked pointer it roots through the existing returnRoots.

declare void @use(ptr)

define void @caller(ptr addrspace(10) %v) {
entry:
  %sret = alloca { ptr addrspace(10), i64 }, align 8
  %roots = alloca [1 x ptr addrspace(10)], align 8
  call void @callee(ptr "enzyme_sret"="{ ptr addrspace(10), i64 }" %sret, ptr "enzymejl_returnRoots"="1" %roots, ptr addrspace(10) %v)
  call void @use(ptr %roots)
  ret void
}

define internal void @callee(ptr noalias writeonly "enzyme_sret"="{ ptr addrspace(10), i64 }" %sret, ptr noalias writeonly "enzymejl_returnRoots"="1" %roots, ptr addrspace(10) %v) {
entry:
  store ptr addrspace(10) %v, ptr %roots, align 8
  %t0 = insertvalue { ptr addrspace(10), i64 } undef, i64 7, 1
  %t1 = insertvalue { ptr addrspace(10), i64 } %t0, ptr addrspace(10) %v, 0
  store { ptr addrspace(10), i64 } %t1, ptr %sret, align 8
  ret void
}

; CHECK-LABEL: define void @caller(ptr addrspace(10) %v)
; CHECK-NEXT: entry:
; CHECK-NEXT:   %stack_sret = alloca { ptr addrspace(10), i64 }, align 8
; CHECK-NEXT:   %stack_roots_AT = alloca [1 x ptr addrspace(10)], align 8
; CHECK-NEXT:   call void @callee(ptr sret({ ptr addrspace(10), i64 }) %stack_sret, ptr "enzymejl_returnRoots"="1" %stack_roots_AT, ptr addrspace(10) %v)
; CHECK-NEXT:   call void @use(ptr %stack_roots_AT)
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
;
; CHECK-LABEL: define internal void @callee(ptr noalias sret({ ptr addrspace(10), i64 }) %0, ptr noalias writeonly "enzymejl_returnRoots"="1" %1, ptr addrspace(10) %v)
; CHECK-NEXT: entry:
; CHECK-NEXT:   store ptr addrspace(10) %v, ptr %1, align 8
; CHECK-NEXT:   %t0 = insertvalue { ptr addrspace(10), i64 } undef, i64 7, 1
; CHECK-NEXT:   %t1 = insertvalue { ptr addrspace(10), i64 } %t0, ptr addrspace(10) %v, 0
; CHECK-NEXT:   store { ptr addrspace(10), i64 } %t1, ptr %0, align 8
; CHECK-NEXT:   ret void
; CHECK-NEXT: }
