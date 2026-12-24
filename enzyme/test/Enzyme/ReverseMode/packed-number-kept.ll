; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi

; h holds { int flag; float v; }. The larger of h and 0, h if it is above a limit,
; or h with its flag changed, is stored without being read again, and holds the
; same v. The program returns how many of the derivatives are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

declare void @__enzyme_autodiff(...)

@zero64 = internal constant i64 0
@x = internal constant { i32, float } { i32 3, float 1.500000e+00 }
@out = internal global { i32, float } zeroinitializer
@dx = internal global { i32, float } zeroinitializer
@dout = internal global { i32, float } zeroinitializer

; the larger of h and 0
define void @larger(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %z = load i64, ptr @zero64, align 8
  %c = icmp ugt i64 %h, %z
  %k = select i1 %c, i64 %h, i64 %z
  store i64 %k, ptr %out, align 4
  ret void
}

; h > 100 ? h : 0
define void @limited(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %c = icmp ugt i64 %h, 100
  %k = select i1 %c, i64 %h, i64 0
  store i64 %k, ptr %out, align 4
  ret void
}

; h | 1
define void @set(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %k = or i64 %h, 1
  store i64 %k, ptr %out, align 4
  ret void
}

; h & -2
define void @cleared(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %k = and i64 %h, -2
  store i64 %k, ptr %out, align 4
  ret void
}

; h ^ 1
define void @flipped(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %e = sitofp i32 %n to double
  %vi = load i32, ptr %vp, align 4
  %nz = zext i32 %n to i64
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %h = or i64 %vs, %nz
  %k = xor i64 %h, 1
  store i64 %k, ptr %out, align 4
  ret void
}

; h ^ 1 with a flag that is written in the code
define void @literal(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %vi = bitcast float %vf to i32
  %vz = zext i32 %vi to i64
  %vs = shl nuw i64 %vz, 32
  %h = or i64 %vs, 6
  %k = xor i64 %h, 1
  store i64 %k, ptr %out, align 4
  ret void
}

; c ? { 0, v } : { 10, 0 }
define void @chosen(ptr %x, ptr %out) {
entry:
  %vp = getelementptr i8, ptr %x, i64 4
  %vf = load float, ptr %vp, align 4
  %vd = fpext float %vf to double
  %n = load i32, ptr %x, align 4
  %vi = load i32, ptr %vp, align 4
  %vz = zext i32 %vi to i64
  %vs = shl i64 %vz, 32
  %c = icmp sgt i32 %n, 1
  br i1 %c, label %join, label %other

other:
  br label %join

join:
  %k = phi i64 [ %vs, %entry ], [ 10, %other ]
  store i64 %k, ptr %out, align 4
  ret void
}

; Puts 7 into @dout, and 0 elsewhere
define internal void @prepare() noinline {
entry:
  %from = getelementptr i8, ptr @dout, i64 4
  store i64 0, ptr @out, align 4
  store i64 0, ptr @dx, align 4
  store float 7.000000e+00, ptr %from, align 4
  ret void
}

; Whether @dx did not get the 7, or @dout still has it, or @out does not hold 1.5
define internal i32 @wrong() noinline {
entry:
  %to = getelementptr i8, ptr @dx, i64 4
  %op = getelementptr i8, ptr @out, i64 4
  %d = load float, ptr %to, align 4
  %o = load float, ptr %op, align 4
  %w0 = fcmp une float %d, 7.000000e+00
  %w1 = fcmp une float %o, 1.500000e+00
  %from = getelementptr i8, ptr @dout, i64 4
  %s = load float, ptr %from, align 4
  %w2 = fcmp une float %s, 0.000000e+00
  %w3 = or i1 %w0, %w1
  %w = or i1 %w3, %w2
  %r = zext i1 %w to i32
  ret i32 %r
}

define i32 @main() {
entry:
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @larger, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %larger = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @limited, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %limited = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @set, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %set = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @cleared, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %cleared = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @flipped, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %flipped = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @literal, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %literal = call i32 @wrong()
  call void @prepare()
  call void (...) @__enzyme_autodiff(ptr @chosen, metadata !"enzyme_dup", ptr @x, ptr @dx, metadata !"enzyme_dup", ptr @out, ptr @dout)
  %chosen = call i32 @wrong()
  %r0 = add i32 %larger, %set
  %r1 = add i32 %r0, %cleared
  %r2 = add i32 %r1, %flipped
  %r3 = add i32 %r2, %literal
  %r4 = add i32 %r3, %chosen
  %r = add i32 %r4, %limited
  ret i32 %r
}
