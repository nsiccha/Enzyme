; RUN: if [ %llvmver -lt 16 ]; then %opt < %s %loadEnzyme -enzyme -enzyme-preopt=false -mem2reg -simplifycfg -S | FileCheck %s; fi
; RUN: %opt < %s %newLoadEnzyme -enzyme-preopt=false -passes="enzyme,function(mem2reg,%simplifycfg)" -S | FileCheck %s

; LLVM may zero adjacent fields of a record with one memset addressed from an
; earlier field's pointer (here field 0 plus 8 bytes, covering field 1 and 2
; (double) and field 3 (i8)). The field pointer's own type tree covers only
; that field, but the record's covers every byte the memset writes.

%rec = type { double, double, double, i8 }

declare double @__enzyme_autodiff(...)

declare void @llvm.memset.p0i8.i64(i8* nocapture writeonly, i8, i64, i1)

define double @f(double %x) {
entry:
  %a = alloca %rec, align 8
  %f0 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 0
  store double %x, double* %f0, align 8
  %f1.alias = getelementptr inbounds double, double* %f0, i64 1
  %f1.i8 = bitcast double* %f1.alias to i8*
  call void @llvm.memset.p0i8.i64(i8* noundef nonnull align 8 dereferenceable(17) %f1.i8, i8 0, i64 17, i1 false)
  %f1 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 1
  %f2 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 2
  %f3 = getelementptr inbounds %rec, %rec* %a, i64 0, i32 3
  %v0 = load double, double* %f0, align 8
  %v1 = load double, double* %f1, align 8
  %v2 = load double, double* %f2, align 8
  %b = load i8, i8* %f3, align 8
  %bf = uitofp i8 %b to double
  %m = fmul double %v0, %v0
  %s1 = fadd double %m, %v1
  %s2 = fadd double %s1, %v2
  %s3 = fadd double %s2, %bf
  ret double %s3
}

define double @df(double %x) {
entry:
  %r = tail call double (...) @__enzyme_autodiff(double (double)* @f, double %x)
  ret double %r
}

; The memset is split by type: the i8 field's shadow is zeroed beside the primal
; memset, the two doubles' shadow in the reverse pass, after their loads' adjoints.
; CHECK: define internal { double } @diffef(double %x, double %differeturn)
; CHECK: call void @llvm.memset.p0i8.i64(i8* {{.*}}%f1.i8, i8 0, i64 17, i1 false)
; CHECK-NEXT: %0 = getelementptr inbounds i8, i8* %"f1.i8'ipc", i32 16
; CHECK-NEXT: call void @llvm.memset.p0i8.i64(i8* {{.*}}%0, i8 0, i64 1, i1 false)
; CHECK: store double %{{[0-9]+}}, double* %"f1'ipg"
; CHECK: call void @llvm.memset.p0i8.i64(i8* {{.*}}%"f1.i8'ipc", i8 0, i64 16, i1 false)
; CHECK: ret { double }
