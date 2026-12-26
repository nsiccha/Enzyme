; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S | FileCheck %s; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme,default<O2>" -S | %lli - | FileCheck %s --check-prefix=EXEC; fi

; Enzyme marks a parameter readnone, readonly or writeonly from what a function
; does with it. A function that gets the address back from a call, or finds it in
; memory that a callee wrote, and uses it there accesses the parameter's memory.
; Were the parameter marked as if it did not, LLVM would delete the load of the
; result, or the store of the input, in the caller, and the derivative would be 0
; without an error.

@fmt = private unnamed_addr constant [10 x i8] c"%s %g %g\0A\00"
@n1 = private unnamed_addr constant [6 x i8] c"write\00"
@n2 = private unnamed_addr constant [5 x i8] c"read\00"
@n3 = private unnamed_addr constant [7 x i8] c"stored\00"
@n5 = private unnamed_addr constant [5 x i8] c"pair\00"
@n6 = private unnamed_addr constant [8 x i8] c"integer\00"

declare double @__enzyme_autodiff(...)
declare i32 @printf(ptr, ...)
declare ptr @llvm.ptrmask.p0.i64(ptr, i64)

define internal ptr @next(ptr readnone %p) noinline nounwind willreturn readnone {
  %q = getelementptr inbounds i8, ptr %p, i64 8
  ret ptr %q
}

define internal i64 @nextint(ptr readnone %p) noinline nounwind willreturn readnone {
  %i = ptrtoint ptr %p to i64
  %q = add i64 %i, 8
  ret i64 %q
}

define internal { ptr, i64 } @span(ptr readnone %p) noinline nounwind willreturn readnone {
  %q = getelementptr inbounds i8, ptr %p, i64 8
  %a = insertvalue { ptr, i64 } undef, ptr %q, 0
  %b = insertvalue { ptr, i64 } %a, i64 1, 1
  ret { ptr, i64 } %b
}

define internal void @keep(ptr nocapture writeonly %slot, ptr %p) noinline nounwind willreturn argmemonly writeonly {
  %q = getelementptr inbounds i8, ptr %p, i64 8
  store ptr %q, ptr %slot, align 8
  ret void
}

define internal void @writes(ptr nocapture readonly %s, ptr nocapture writeonly %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %p = call ptr @next(ptr %r)
  store double %y, ptr %p, align 8
  ret void
}

define internal double @reads(ptr nocapture %r) noinline nounwind willreturn {
  %p = call ptr @next(ptr %r)
  %x = load double, ptr %p, align 8
  %y = fmul double %x, %x
  ret double %y
}

define internal double @readskept(ptr nocapture %r) noinline nounwind willreturn {
  %slot = alloca ptr, align 8
  call void @keep(ptr %slot, ptr %r)
  %p = load ptr, ptr %slot, align 8
  %x = load double, ptr %p, align 8
  %y = fmul double %x, %x
  ret double %y
}

; llvm.ptrmask does not capture its operand, but returns an address based on it.
define void @writesmasked(ptr nocapture readonly %s, ptr nocapture %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %o = getelementptr inbounds i8, ptr %r, i64 8
  %p = call ptr @llvm.ptrmask.p0.i64(ptr %o, i64 -8)
  store double %y, ptr %p, align 8
  ret void
}

define internal void @writespair(ptr nocapture readonly %s, ptr nocapture %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %a = call { ptr, i64 } @span(ptr %r)
  %p = extractvalue { ptr, i64 } %a, 0
  store double %y, ptr %p, align 8
  ret void
}

define internal void @writesinteger(ptr nocapture readonly %s, ptr nocapture %r) noinline nounwind willreturn {
  %x = load double, ptr %s, align 8
  %y = fmul double %x, %x
  %i = call i64 @nextint(ptr %r)
  %p = inttoptr i64 %i to ptr
  store double %y, ptr %p, align 8
  ret void
}

define internal i1 @valid(ptr %p) noinline nounwind willreturn readnone {
  %c = icmp ne ptr %p, null
  ret i1 %c
}

define internal double @number(ptr %p) noinline nounwind willreturn readnone {
  %i = ptrtoint ptr %p to i64
  %d = uitofp i64 %i to double
  ret double %d
}

; Neither result has room for the address, and the callees write no memory.
define double @noaddress(ptr %r) noinline nounwind willreturn {
  %v = call i1 @valid(ptr %r)
  %n = call double @number(ptr %r)
  %x = select i1 %v, double %n, double 0.0
  ret double %x
}

; CHECK: define internal void @writes(ptr {{(nocapture readonly|readonly captures\(none\))}} %s, ptr {{(nocapture writeonly|writeonly captures\(none\))}} %r)
; CHECK: define internal double @reads(ptr {{(nocapture readonly|readonly captures\(none\))}} %r)
; CHECK: define internal double @readskept(ptr {{(nocapture|captures\(none\))}} %r)
; CHECK: define void @writesmasked(ptr {{(nocapture readonly|readonly captures\(none\))}} %s, ptr {{(nocapture writeonly|writeonly captures\(none\))}} %r)
; CHECK: define internal void @writespair(ptr {{(nocapture readonly|readonly captures\(none\))}} %s, ptr {{(nocapture writeonly|writeonly captures\(none\))}} %r)
; CHECK: define internal void @writesinteger(ptr {{(nocapture readonly|readonly captures\(none\))}} %s, ptr {{(nocapture writeonly|writeonly captures\(none\))}} %r)
; CHECK: define double @noaddress(ptr readnone %r)

define internal double @fwrite(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @writes(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal double @fread(ptr %s) {
  %r = alloca [2 x double], align 16
  %x = load double, ptr %s, align 8
  %p = getelementptr inbounds i8, ptr %r, i64 8
  store double %x, ptr %p, align 8
  %v = call double @reads(ptr %r)
  ret double %v
}

define internal double @fstored(ptr %s) {
  %r = alloca [2 x double], align 16
  %x = load double, ptr %s, align 8
  %p = getelementptr inbounds i8, ptr %r, i64 8
  store double %x, ptr %p, align 8
  %v = call double @readskept(ptr %r)
  ret double %v
}

define internal double @fpair(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @writespair(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal double @finteger(ptr %s) {
  %r = alloca [2 x double], align 16
  call void @writesinteger(ptr %s, ptr %r)
  %p = getelementptr inbounds i8, ptr %r, i64 8
  %v = load double, ptr %p, align 8
  ret double %v
}

define internal void @report(ptr %name, double %v, ptr %ds) noinline {
  %g = load double, ptr %ds, align 8
  %c = call i32 (ptr, ...) @printf(ptr @fmt, ptr %name, double %v, double %g)
  store double 0.0, ptr %ds, align 8
  ret void
}

define i32 @main() {
  %s = alloca double, align 8
  %ds = alloca double, align 8
  store double 3.0, ptr %s, align 8
  store double 0.0, ptr %ds, align 8

  %v1 = call double @fwrite(ptr %s)
  %d1 = call double (...) @__enzyme_autodiff(ptr @fwrite, ptr %s, ptr %ds)
  call void @report(ptr @n1, double %v1, ptr %ds)

  %v2 = call double @fread(ptr %s)
  %d2 = call double (...) @__enzyme_autodiff(ptr @fread, ptr %s, ptr %ds)
  call void @report(ptr @n2, double %v2, ptr %ds)

  %v3 = call double @fstored(ptr %s)
  %d3 = call double (...) @__enzyme_autodiff(ptr @fstored, ptr %s, ptr %ds)
  call void @report(ptr @n3, double %v3, ptr %ds)

  %v5 = call double @fpair(ptr %s)
  %d5 = call double (...) @__enzyme_autodiff(ptr @fpair, ptr %s, ptr %ds)
  call void @report(ptr @n5, double %v5, ptr %ds)

  %v6 = call double @finteger(ptr %s)
  %d6 = call double (...) @__enzyme_autodiff(ptr @finteger, ptr %s, ptr %ds)
  call void @report(ptr @n6, double %v6, ptr %ds)
  ret i32 0
}

; EXEC: write 9 6
; EXEC-NEXT: read 9 6
; EXEC-NEXT: stored 9 6
; EXEC-NEXT: pair 9 6
; EXEC-NEXT: integer 9 6
