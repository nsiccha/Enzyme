; RUN: if [ %llvmver -ge 16 ]; then not %opt < %s %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -disable-output 2>&1 | FileCheck %s; fi

; struct { double x; int flag; float v; }: the last two in an integer, stored
; without being read again. A loop changes the flag. The integer is a phi, which
; must not count as an integer as a whole because of the flag. That would lose the
; derivative of v without a message.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare double @__enzyme_autodiff(...)

@enzyme_dup = external global i32

define internal double @f(ptr %x, ptr %out) {
entry:
  %np = getelementptr i8, ptr %x, i64 8
  %vp = getelementptr i8, ptr %x, i64 12
  %x0 = load double, ptr %x, align 8
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %np, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  br label %l
l:
  %p = phi i64 [ %h, %entry ], [ %k, %l ]
  %i = phi i64 [ 0, %entry ], [ %i1, %l ]
  %k = xor i64 %p, 1
  %i1 = add i64 %i, 1
  %c = icmp eq i64 %i1, 2
  br i1 %c, label %end, label %l
end:
  store i64 %k, ptr %out, align 4
  %r = fmul double %x0, %e
  ret double %r
}

define void @df(ptr %x, ptr %dx, ptr %out, ptr %dout) {
entry:
  %d = load i32, ptr @enzyme_dup, align 4
  call double (...) @__enzyme_autodiff(ptr @f, i32 %d, ptr %x, ptr %dx, i32 %d, ptr %out, ptr %dout)
  ret void
}

; CHECK: cannot handle unknown binary operator:   %k = xor i64 %p, 1
