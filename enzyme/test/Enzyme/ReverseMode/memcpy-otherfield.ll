; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; A copy of fields 1 to 3 of one record (double, double, i8) into another,
; with both addresses taken from field 0's pointer plus 8 bytes. Neither
; field pointer types the bytes past field 0; both records type all of them.

%rec = type { double, double, double, i8 }

declare double @__enzyme_autodiff(...)

declare void @llvm.memcpy.p0i8.p0i8.i64(i8* noalias nocapture writeonly, i8* noalias nocapture readonly, i64, i1)

define double @f(double %x) {
entry:
  %a = alloca %rec, align 8
  %b = alloca %rec, align 8
  %a1 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 1
  %a2 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 2
  %a3 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 3
  %sq = fmul double %x, %x
  store double %x, double* %a1, align 8
  store double %sq, double* %a2, align 8
  store i8 1, i8* %a3, align 8
  %a0 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 0
  %b0 = getelementptr inbounds %rec, %rec* %b, i64 0, i32 0
  %a0.next = getelementptr inbounds double, double* %a0, i64 1
  %b0.next = getelementptr inbounds double, double* %b0, i64 1
  %src = bitcast double* %a0.next to i8*
  %dst = bitcast double* %b0.next to i8*
  call void @llvm.memcpy.p0i8.p0i8.i64(i8* align 8 %dst, i8* align 8 %src, i64 17, i1 false)
  %b1 = getelementptr inbounds %rec, %rec* %b, i64 0, i32 1
  %b2 = getelementptr inbounds %rec, %rec* %b, i64 0, i32 2
  %b3 = getelementptr inbounds %rec, %rec* %b, i64 0, i32 3
  %v1 = load double, double* %b1, align 8
  %v2 = load double, double* %b2, align 8
  %c = load i8, i8* %b3, align 8
  %cf = uitofp i8 %c to double
  %s1 = fadd double %v1, %v2
  %s2 = fadd double %s1, %cf
  ret double %s2
}

define double @df(double %x) {
entry:
  %r = tail call double (...) @__enzyme_autodiff(double (double)* @f, double %x)
  ret double %r
}

; The copy is split by type: the i8 field's shadow is copied forward, the two
; doubles' adjoints are added back from the destination to the source in reverse.
; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK: %0 = getelementptr inbounds i8, i8* %"dst'ipc", i64 16
; CHECK-NEXT: %1 = getelementptr inbounds i8, i8* %"src'ipc", i64 16
; CHECK-NEXT: call void @llvm.memcpy.p0i8.p0i8.i64(i8* align 8 %0, i8* align 8 %1, i64 1, i1 false)
; CHECK: %{{[0-9]+}} = bitcast i8* %"dst'ipc" to double*
; CHECK-NEXT: %{{[0-9]+}} = bitcast i8* %"src'ipc" to double*
; CHECK: icmp eq i64 2, %idx.next.i
; CHECK: __enzyme_memcpyadd_doubleda8sa8.exit:
; CHECK: ret { double }
