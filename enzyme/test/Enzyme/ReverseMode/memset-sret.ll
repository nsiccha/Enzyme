; RUN: if [ %llvmver -ge 16 ]; then %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S | %lli -; fi
;
; Only the last field of each of the first two results is read. Nothing
; types the leading 32 bytes. Taking the address of the last field before
; clearing the prefix, or writing that field on either incoming path,
; does not write the prefix. The third result has a live double inside
; the clear. Its adjoint must not reach the store of x that was erased.

%record = type { ptr, ptr, [2 x double], double }

declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)
declare double @__enzyme_autodiff(...)

define internal void @square(ptr noalias writeonly sret(%record) %out, double %x) noinline {
entry:
  %y = getelementptr inbounds i8, ptr %out, i64 32
  %xx = fmul double %x, %x
  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 32, i1 false)
  store double %xx, ptr %y
  ret void
}

define internal void @piecewise(ptr noalias writeonly sret(%record) %out, double %x) noinline {
entry:
  %y = getelementptr inbounds i8, ptr %out, i64 32
  %positive = fcmp ogt double %x, 0.0
  br i1 %positive, label %pos, label %neg

pos:
  store double %x, ptr %y
  br label %join

neg:
  %nx = fneg double %x
  store double %nx, ptr %y
  br label %join

join:
  %prefix = getelementptr inbounds i8, ptr %out, i64 0
  call void @llvm.memset.p0.i64(ptr %prefix, i8 0, i64 32, i1 false)
  ret void
}

define internal void @overwrite(ptr noalias writeonly sret(%record) %out, double %x) noinline {
entry:
  %field = getelementptr inbounds i8, ptr %out, i64 16
  store double %x, ptr %field
  call void @llvm.memset.p0.i64(ptr %out, i8 0, i64 32, i1 false)
  ret void
}

define double @loss(double %x) {
entry:
  %a = alloca %record
  %b = alloca %record
  %c = alloca %record
  call void @square(ptr sret(%record) %a, double %x)
  call void @piecewise(ptr sret(%record) %b, double %x)
  call void @overwrite(ptr sret(%record) %c, double %x)
  %ap = getelementptr inbounds i8, ptr %a, i64 32
  %bp = getelementptr inbounds i8, ptr %b, i64 32
  %cp = getelementptr inbounds i8, ptr %c, i64 16
  %av = load double, ptr %ap
  %bv = load double, ptr %bp
  %cv = load double, ptr %cp
  %sum = fadd double %av, %bv
  %result = fadd double %sum, %cv
  ret double %result
}

; d/dx (x*x + abs(x) + 0) = 2*x + sign(x) away from zero.
define i32 @main() {
entry:
  %p = call double (...) @__enzyme_autodiff(ptr @loss, double 3.0)
  %n = call double (...) @__enzyme_autodiff(ptr @loss, double -2.0)
  %pos = fcmp oeq double %p, 7.0
  %neg = fcmp oeq double %n, -5.0
  %ok = and i1 %pos, %neg
  %rc = select i1 %ok, i32 0, i32 1
  ret i32 %rc
}
