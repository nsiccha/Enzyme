; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -enzyme-mixed-activity-error=0 -passes="enzyme" -o /dev/null -S 2>&1 | FileCheck %s; fi

; Each message names the values of the differentiated function by their numbers
; in that function, also after a message about another function.

declare double @__enzyme_autodiff(...)

define double @f(ptr noalias %x, ptr noalias %k, ptr noalias %y) {
  %1 = getelementptr inbounds ptr, ptr %x, i64 1
  store ptr %k, ptr %1, align 8
  %2 = load double, ptr %y, align 8
  %3 = fmul double %2, 1.500000e+00
  store double %3, ptr %y, align 8
  %4 = getelementptr inbounds i8, ptr %k, i64 8
  %5 = getelementptr inbounds ptr, ptr %x, i64 2
  store ptr %4, ptr %5, align 8
  ret double %3
}

define double @g(ptr noalias %x, ptr noalias %k, ptr noalias %y) {
  %1 = load double, ptr %y, align 8
  %2 = getelementptr inbounds ptr, ptr %x, i64 3
  store ptr %k, ptr %2, align 8
  ret double %1
}

define void @d(ptr %x, ptr %dx, ptr %k, ptr %y, ptr %dy) {
  %1 = call double (...) @__enzyme_autodiff(ptr @f, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %y, ptr %dy)
  %2 = call double (...) @__enzyme_autodiff(ptr @g, metadata !"enzyme_dup", ptr %x, ptr %dx, metadata !"enzyme_const", ptr %k, metadata !"enzyme_dup", ptr %y, ptr %dy)
  ret void
}

; CHECK-DAG: in function preprocess_f {{.*}}Mismatched activity for:   store ptr %4, ptr %5, align 8 const val:   %4 = getelementptr inbounds i8, ptr %k, i64 8
; CHECK-DAG: in function preprocess_f {{.*}}Mismatched activity for:   store ptr %k, ptr %1, align 8 const val: ptr %k
; CHECK-DAG: in function preprocess_g {{.*}}Mismatched activity for:   store ptr %k, ptr %2, align 8 const val: ptr %k
