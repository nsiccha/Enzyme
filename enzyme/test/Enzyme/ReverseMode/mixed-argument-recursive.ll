; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme,verify" -S %s -o %t && %lli %t; fi
; RUN: if [ %llvmver -ge 16 ]; then %opt %OPnewLoadEnzyme -enzyme-preopt=false -passes="enzyme" -S %s | FileCheck %s; fi

; A recursive function takes a number and a pointer in one argument, or a float
; and an int in one i64, and counts down from a constant. The copy that takes
; them in pieces has to call itself. If it calls the original function, each
; depth gets a derivative of its own, about a hundred of them, and @nested does
; not end. The program returns how many of the gradients are wrong.
target datalayout = "e-m:e-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-linux-gnu"

@x = internal global [4 x double] [double 2.0, double 3.0, double 5.0, double 7.0]
@dx = internal global [4 x double] zeroinitializer

; The number times the next n values. The result is x[0] x[1] x[2].
define internal double @product({ double, ptr } %h, i64 %n) noinline {
entry:
  %acc = extractvalue { double, ptr } %h, 0
  %x = extractvalue { double, ptr } %h, 1
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

last:
  ret double %acc

more:
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %n1 = sub i64 %n, 1
  %m = fmul double %v, %acc
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %d = call double @product({ double, ptr } %b, i64 %n1)
  ret double %d
}

define double @argument(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %v, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %r = call double @product({ double, ptr } %b, i64 2)
  ret double %r
}

; The same with a float and the count of the steps so far in one i64. The
; result is the product times the count, 3 x[0] x[1] x[2].
define internal double @packed(i64 %h, ptr %x, i64 %n) noinline {
entry:
  %low = trunc i64 %h to i32
  %acc = bitcast i32 %low to float
  %high = lshr i64 %h, 32
  %steps = trunc i64 %high to i32
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

last:
  %e = fpext float %acc to double
  %s = sitofp i32 %steps to double
  %es = fmul double %e, %s
  ret double %es

more:
  %v = load double, ptr %x, align 8
  %vf = fptrunc double %v to float
  %q = getelementptr double, ptr %x, i64 1
  %n1 = sub i64 %n, 1
  %m = fmul float %vf, %acc
  %steps1 = add i32 %steps, 1
  %mi = bitcast float %m to i32
  %ml = zext i32 %mi to i64
  %sl = zext i32 %steps1 to i64
  %sh = shl i64 %sl, 32
  %b = or i64 %sh, %ml
  %d = call double @packed(i64 %b, ptr %q, i64 %n1)
  ret double %d
}

define double @integer(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %vf = fptrunc double %v to float
  %q = getelementptr double, ptr %x, i64 1
  %vi = bitcast float %vf to i32
  %z = zext i32 %vi to i64
  %b = or i64 %z, 4294967296 ; 1 step
  %r = call double @packed(i64 %b, ptr %q, i64 2)
  ret double %r
}

; It returns such a pair, too: the product and the place it got to. The result
; is x[0] x[1] x[2] x[3].
define internal { double, ptr } @walk({ double, ptr } %h, i64 %n) noinline {
entry:
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

last:
  ret { double, ptr } %h

more:
  %acc = extractvalue { double, ptr } %h, 0
  %x = extractvalue { double, ptr } %h, 1
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %n1 = sub i64 %n, 1
  %m = fmul double %v, %acc
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %d = call { double, ptr } @walk({ double, ptr } %b, i64 %n1)
  %dn = extractvalue { double, ptr } %d, 0
  %dp = extractvalue { double, ptr } %d, 1
  %c = insertvalue { double, ptr } undef, double %dn, 0
  %e = insertvalue { double, ptr } %c, ptr %dp, 1
  ret { double, ptr } %e
}

define double @both(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %v, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %d = call { double, ptr } @walk({ double, ptr } %b, i64 2)
  %dn = extractvalue { double, ptr } %d, 0
  %dp = extractvalue { double, ptr } %d, 1
  %w = load double, ptr %dp, align 8
  %r = fmul double %dn, %w
  ret double %r
}

; The same with one return, where the result of the recursive call is used as a
; whole. Compilers write it so. The copy that stores its number to memory puts
; the number back into the result, and this must not count as a use of the
; number that the call returns: compiling did not end.
define internal { double, ptr } @merged({ double, ptr } %h, i64 %n) noinline {
entry:
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

more:
  %acc = extractvalue { double, ptr } %h, 0
  %x = extractvalue { double, ptr } %h, 1
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %n1 = sub i64 %n, 1
  %m = fmul double %v, %acc
  %a = insertvalue { double, ptr } undef, double %m, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %d = call { double, ptr } @merged({ double, ptr } %b, i64 %n1)
  br label %last

last:
  %r = phi { double, ptr } [ %h, %entry ], [ %d, %more ]
  ret { double, ptr } %r
}

define double @one_return(ptr %x) {
entry:
  %v = load double, ptr %x, align 8
  %q = getelementptr double, ptr %x, i64 1
  %a = insertvalue { double, ptr } undef, double %v, 0
  %b = insertvalue { double, ptr } %a, ptr %q, 1
  %d = call { double, ptr } @merged({ double, ptr } %b, i64 2)
  %dn = extractvalue { double, ptr } %d, 0
  %dp = extractvalue { double, ptr } %d, 1
  %w = load double, ptr %dp, align 8
  %r = fmul double %dn, %w
  ret double %r
}

; One recursive call gets the result of another. The result is x[0]^3 x[1].
define internal double @twice({ double, ptr } %h, i64 %n) noinline {
entry:
  %acc = extractvalue { double, ptr } %h, 0
  %x = extractvalue { double, ptr } %h, 1
  %stop = icmp eq i64 %n, 0
  br i1 %stop, label %last, label %more

last:
  ret double %acc

more:
  %n1 = sub i64 %n, 1
  %u = call double @twice({ double, ptr } %h, i64 %n1)
  %v = load double, ptr %x, align 8
  %m = fmul double %v, %u
  %a = insertvalue { double, ptr } %h, double %m, 0
  %w = call double @twice({ double, ptr } %a, i64 %n1)
  ret double %w
}

define double @nested(ptr %x) {
entry:
  %q = getelementptr double, ptr %x, i64 1
  %v = load double, ptr %q, align 8
  %a = insertvalue { double, ptr } undef, double %v, 0
  %b = insertvalue { double, ptr } %a, ptr %x, 1
  %r = call double @twice({ double, ptr } %b, i64 2)
  ret double %r
}

define i32 @main() {
entry:
  call void (...) @__enzyme_autodiff(ptr @argument, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %argument.d0 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 0), align 8
  %argument.w0 = fcmp une double %argument.d0, 15.0
  %argument.i0 = zext i1 %argument.w0 to i32
  %bad1 = add i32 0, %argument.i0
  %argument.d1 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 1), align 8
  %argument.w1 = fcmp une double %argument.d1, 10.0
  %argument.i1 = zext i1 %argument.w1 to i32
  %bad2 = add i32 %bad1, %argument.i1
  %argument.d2 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 2), align 8
  %argument.w2 = fcmp une double %argument.d2, 6.0
  %argument.i2 = zext i1 %argument.w2 to i32
  %bad3 = add i32 %bad2, %argument.i2
  %argument.d3 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 3), align 8
  %argument.w3 = fcmp une double %argument.d3, 0.0
  %argument.i3 = zext i1 %argument.w3 to i32
  %bad4 = add i32 %bad3, %argument.i3
  store [4 x double] zeroinitializer, ptr @dx, align 8
  call void (...) @__enzyme_autodiff(ptr @integer, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %integer.d0 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 0), align 8
  %integer.w0 = fcmp une double %integer.d0, 45.0
  %integer.i0 = zext i1 %integer.w0 to i32
  %bad5 = add i32 %bad4, %integer.i0
  %integer.d1 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 1), align 8
  %integer.w1 = fcmp une double %integer.d1, 30.0
  %integer.i1 = zext i1 %integer.w1 to i32
  %bad6 = add i32 %bad5, %integer.i1
  %integer.d2 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 2), align 8
  %integer.w2 = fcmp une double %integer.d2, 18.0
  %integer.i2 = zext i1 %integer.w2 to i32
  %bad7 = add i32 %bad6, %integer.i2
  %integer.d3 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 3), align 8
  %integer.w3 = fcmp une double %integer.d3, 0.0
  %integer.i3 = zext i1 %integer.w3 to i32
  %bad8 = add i32 %bad7, %integer.i3
  store [4 x double] zeroinitializer, ptr @dx, align 8
  call void (...) @__enzyme_autodiff(ptr @both, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %both.d0 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 0), align 8
  %both.w0 = fcmp une double %both.d0, 105.0
  %both.i0 = zext i1 %both.w0 to i32
  %bad9 = add i32 %bad8, %both.i0
  %both.d1 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 1), align 8
  %both.w1 = fcmp une double %both.d1, 70.0
  %both.i1 = zext i1 %both.w1 to i32
  %bad10 = add i32 %bad9, %both.i1
  %both.d2 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 2), align 8
  %both.w2 = fcmp une double %both.d2, 42.0
  %both.i2 = zext i1 %both.w2 to i32
  %bad11 = add i32 %bad10, %both.i2
  %both.d3 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 3), align 8
  %both.w3 = fcmp une double %both.d3, 30.0
  %both.i3 = zext i1 %both.w3 to i32
  %bad12 = add i32 %bad11, %both.i3
  store [4 x double] zeroinitializer, ptr @dx, align 8
  call void (...) @__enzyme_autodiff(ptr @nested, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %nested.d0 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 0), align 8
  %nested.w0 = fcmp une double %nested.d0, 36.0
  %nested.i0 = zext i1 %nested.w0 to i32
  %bad13 = add i32 %bad12, %nested.i0
  %nested.d1 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 1), align 8
  %nested.w1 = fcmp une double %nested.d1, 8.0
  %nested.i1 = zext i1 %nested.w1 to i32
  %bad14 = add i32 %bad13, %nested.i1
  %nested.d2 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 2), align 8
  %nested.w2 = fcmp une double %nested.d2, 0.0
  %nested.i2 = zext i1 %nested.w2 to i32
  %bad15 = add i32 %bad14, %nested.i2
  %nested.d3 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 3), align 8
  %nested.w3 = fcmp une double %nested.d3, 0.0
  %nested.i3 = zext i1 %nested.w3 to i32
  %bad16 = add i32 %bad15, %nested.i3
  store [4 x double] zeroinitializer, ptr @dx, align 8
  call void (...) @__enzyme_autodiff(ptr @one_return, metadata !"enzyme_dup", ptr @x, ptr @dx)
  %one_return.d0 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 0), align 8
  %one_return.w0 = fcmp une double %one_return.d0, 105.0
  %one_return.i0 = zext i1 %one_return.w0 to i32
  %bad17 = add i32 %bad16, %one_return.i0
  %one_return.d1 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 1), align 8
  %one_return.w1 = fcmp une double %one_return.d1, 70.0
  %one_return.i1 = zext i1 %one_return.w1 to i32
  %bad18 = add i32 %bad17, %one_return.i1
  %one_return.d2 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 2), align 8
  %one_return.w2 = fcmp une double %one_return.d2, 42.0
  %one_return.i2 = zext i1 %one_return.w2 to i32
  %bad19 = add i32 %bad18, %one_return.i2
  %one_return.d3 = load double, ptr getelementptr ([4 x double], ptr @dx, i64 0, i64 3), align 8
  %one_return.w3 = fcmp une double %one_return.d3, 30.0
  %one_return.i3 = zext i1 %one_return.w3 to i32
  %bad20 = add i32 %bad19, %one_return.i3
  ret i32 %bad20
}

declare void @__enzyme_autodiff(...)

; Each function gets three derivatives: for the call from outside, for the
; first call of itself, and for all others.
; CHECK-COUNT-3: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_product
; CHECK-NOT: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_product
; CHECK-COUNT-3: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_packed
; CHECK-NOT: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_packed
; CHECK-COUNT-3: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_walk
; CHECK-NOT: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_walk
; CHECK-COUNT-3: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_twice
; CHECK-NOT: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_twice
; CHECK-COUNT-3: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_merged
; CHECK-NOT: define internal {{.*}} @{{(diffe|augmented_)}}preprocess_{{[^(]*}}_merged
