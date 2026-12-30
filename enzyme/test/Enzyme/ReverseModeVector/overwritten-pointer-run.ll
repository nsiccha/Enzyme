; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -S -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 15 ]; then %opt < %s %OPnewLoadEnzyme -passes="enzyme" -enzyme-preopt=false -S -o %t.raw && %lli %t.raw; fi

; The pointer @pick loads is overwritten later, so its shadow must not be loaded
; again on the way back. In several directions that shadow is an aggregate of
; one load each.

@x = internal global [3 x double] [double 3.0, double 5.0, double 7.0]
@d0 = internal global [3 x double] zeroinitializer
@d1 = internal global [3 x double] zeroinitializer
@slot = internal global ptr null
@s0 = internal global ptr null
@s1 = internal global ptr null

@enzyme_dup = external global i32
@enzyme_width = external global i32

declare void @__enzyme_autodiff(...)

; x[0]^2 + x[2]^2 + x[1]^2: rounds 0 and 2 square what %slot points to, which is
; x[0] and then x[1], and round 1 squares x[2].
define double @pick(ptr %slot, ptr %x) {
entry:
  store ptr %x, ptr %slot, align 8
  %y = getelementptr inbounds double, ptr %x, i64 2
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %n, %join ]
  %t = phi double [ 0.000000e+00, %entry ], [ %s, %join ]
  %b = and i64 %i, 1
  %c = icmp eq i64 %b, 0
  br i1 %c, label %one, label %two

one:
  %p1 = load ptr, ptr %slot, align 8
  br label %join

two:
  br label %join

join:
  %p = phi ptr [ %p1, %one ], [ %y, %two ]
  %w = getelementptr inbounds double, ptr %x, i64 %i
  store ptr %w, ptr %slot, align 8
  %a = load double, ptr %p, align 8
  %m = fmul double %a, %a
  %s = fadd double %t, %m
  %n = add i64 %i, 1
  %e = icmp eq i64 %n, 3
  br i1 %e, label %exit, label %loop

exit:
  ret double %s
}

; The same with a local variable that is volatile, as around setjmp.
define double @local(ptr %x) {
entry:
  %slot = alloca ptr, align 8
  store volatile ptr %x, ptr %slot, align 8
  %y = getelementptr inbounds double, ptr %x, i64 2
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %n, %join ]
  %t = phi double [ 0.000000e+00, %entry ], [ %s, %join ]
  %b = and i64 %i, 1
  %c = icmp eq i64 %b, 0
  br i1 %c, label %one, label %two

one:
  %p1 = load volatile ptr, ptr %slot, align 8
  br label %join

two:
  br label %join

join:
  %p = phi ptr [ %p1, %one ], [ %y, %two ]
  %w = getelementptr inbounds double, ptr %x, i64 %i
  store volatile ptr %w, ptr %slot, align 8
  %a = load double, ptr %p, align 8
  %m = fmul double %a, %a
  %s = fadd double %t, %m
  %n = add i64 %i, 1
  %e = icmp eq i64 %n, 3
  br i1 %e, label %exit, label %loop

exit:
  ret double %s
}

; 0 if %d holds 2 * x, 1 otherwise. Clears %d.
define i32 @check(ptr %d) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %n, %loop ]
  %r = phi i1 [ true, %entry ], [ %ok, %loop ]
  %dp = getelementptr inbounds double, ptr %d, i64 %i
  %xp = getelementptr inbounds double, ptr @x, i64 %i
  %dv = load double, ptr %dp, align 8
  %xv = load double, ptr %xp, align 8
  %w = fmul double %xv, 2.000000e+00
  %eq = fcmp oeq double %dv, %w
  %ok = and i1 %r, %eq
  store double 0.000000e+00, ptr %dp, align 8
  %n = add i64 %i, 1
  %e = icmp eq i64 %n, 3
  br i1 %e, label %exit, label %loop

exit:
  %bad = xor i1 %ok, true
  %z = zext i1 %bad to i32
  ret i32 %z
}

define i32 @main() {
entry:
  %dup = load i32, ptr @enzyme_dup, align 4
  %width = load i32, ptr @enzyme_width, align 4
  call void (...) @__enzyme_autodiff(ptr @pick, i32 %dup, ptr @slot, ptr @s0, i32 %dup, ptr @x, ptr @d0)
  %r0 = call i32 @check(ptr @d0)
  call void (...) @__enzyme_autodiff(ptr @pick, i32 %width, i32 2, i32 %dup, ptr @slot, ptr @s0, ptr @s1, i32 %dup, ptr @x, ptr @d0, ptr @d1)
  %r1 = call i32 @check(ptr @d0)
  %r2 = call i32 @check(ptr @d1)
  call void (...) @__enzyme_autodiff(ptr @local, i32 %dup, ptr @x, ptr @d0)
  %r3 = call i32 @check(ptr @d0)
  call void (...) @__enzyme_autodiff(ptr @local, i32 %width, i32 2, i32 %dup, ptr @x, ptr @d0, ptr @d1)
  %r4 = call i32 @check(ptr @d0)
  %r5 = call i32 @check(ptr @d1)
  %b1 = shl i32 %r1, 1
  %b2 = shl i32 %r2, 2
  %b3 = shl i32 %r3, 3
  %b4 = shl i32 %r4, 4
  %b5 = shl i32 %r5, 5
  %o1 = or i32 %r0, %b1
  %o2 = or i32 %o1, %b2
  %o3 = or i32 %o2, %b3
  %o4 = or i32 %o3, %b4
  %o5 = or i32 %o4, %b5
  ret i32 %o5
}
