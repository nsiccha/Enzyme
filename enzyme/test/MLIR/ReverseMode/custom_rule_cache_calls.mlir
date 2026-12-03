// RUN: %eopt %s --split-input-file --enzyme --lower-enzyme-custom-rules-to-func --verify-each | FileCheck %s --enable-var-scope --implicit-check-not="enzyme."

// Finalize caches before split calls capture their argument/result types.
module {
  func.func @constant(%x: f64) -> f64 attributes {enzyme.custom_rule = @constant_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @constant_rule {
    %c = arith.constant 2.0 : f64
    %cache = "enzyme.init"() : () -> !enzyme.Cache<f64>
    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {
      "enzyme.push"(%cache, %c) : (!enzyme.Cache<f64>, f64) -> ()
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {
      %saved = "enzyme.pop"(%cache) : (!enzyme.Cache<f64>) -> f64
      %scaled = arith.mulf %saved, %dy : f64
      enzyme.yield %scaled : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>

  func.func @split_constant(%x: f64, %dy: f64) -> (f64, f64) {
    %y, %tape = enzyme.autodiff_split_mode.primal @constant(%x) <{
      activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64) -> (f64, !enzyme.Tape)
    %dx = enzyme.autodiff_split_mode.reverse @constant(%dy, %tape) <{
      activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64, !enzyme.Tape) -> f64
    return %y, %dx : f64, f64
  }
}

// CHECK-LABEL: func.func @split_constant(%arg0: f64, %arg1: f64) -> (f64, f64) {
// CHECK: %[[P:.*]] = call @constant_rule_primal(%arg0) : (f64) -> f64
// CHECK: %[[R:.*]] = call @constant_rule_reverse(%arg1) : (f64) -> f64
// CHECK: return %[[P]], %[[R]] : f64, f64

// -----

module {
  func.func @argument(%x: f64) -> f64 attributes {enzyme.custom_rule = @argument_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @argument_rule {
    %c = arith.constant 2.0 : f64
    %cache = "enzyme.init"() : () -> !enzyme.Cache<f64>
    enzyme.custom_reverse_rule.augmented_primal (%x: f64) -> f64 {
      "enzyme.push"(%cache, %x) : (!enzyme.Cache<f64>, f64) -> ()
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> f64 {
      %saved = "enzyme.pop"(%cache) : (!enzyme.Cache<f64>) -> f64
      %scaled = arith.mulf %saved, %dy : f64
      enzyme.yield %scaled : f64
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64) -> f64}>

  func.func @split_argument(%x: f64, %dy: f64) -> (f64, f64) {
    %y, %tape = enzyme.autodiff_split_mode.primal @argument(%x) <{
      activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64) -> (f64, !enzyme.Tape)
    %dx = enzyme.autodiff_split_mode.reverse @argument(%dy, %tape) <{
      activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64, !enzyme.Tape) -> f64
    return %y, %dx : f64, f64
  }
}

// CHECK-LABEL: func.func @split_argument(%arg0: f64, %arg1: f64) -> (f64, f64) {
// CHECK: %[[P:.*]]:2 = call @argument_rule_primal(%arg0) : (f64) -> (f64, f64)
// CHECK: %[[R:.*]] = call @argument_rule_reverse(%arg1, %[[P]]#1) : (f64, f64) -> f64
// CHECK: return %[[P]]#0, %[[R]] : f64, f64

// -----

// Removing an enclosing-value cache must not reorder the two surviving
// caches. Their different types make a swapped call-site layout observable.
module {
  func.func @mixed(%x: f64, %y: f32) -> f64 attributes {enzyme.custom_rule = @mixed_rule} {
    return %x : f64
  }
  enzyme.custom_reverse_rule @mixed_rule {
    %c = arith.constant 2.0 : f64
    %cc = "enzyme.init"() : () -> !enzyme.Cache<f64>
    %cx = "enzyme.init"() : () -> !enzyme.Cache<f64>
    %cy = "enzyme.init"() : () -> !enzyme.Cache<f32>
    enzyme.custom_reverse_rule.augmented_primal (%x: f64, %y: f32) -> f64 {
      "enzyme.push"(%cc, %c) : (!enzyme.Cache<f64>, f64) -> ()
      "enzyme.push"(%cx, %x) : (!enzyme.Cache<f64>, f64) -> ()
      "enzyme.push"(%cy, %y) : (!enzyme.Cache<f32>, f32) -> ()
      enzyme.yield %x : f64
    }
    enzyme.custom_reverse_rule.reverse (%dy: f64) -> (f64, f32) {
      %saved_c = "enzyme.pop"(%cc) : (!enzyme.Cache<f64>) -> f64
      %x = "enzyme.pop"(%cx) : (!enzyme.Cache<f64>) -> f64
      %y = "enzyme.pop"(%cy) : (!enzyme.Cache<f32>) -> f32
      %scaled = arith.mulf %saved_c, %dy : f64
      %dx = arith.mulf %x, %scaled : f64
      %dy32 = arith.truncf %dy : f64 to f32
      %dy_out = arith.mulf %y, %dy32 : f32
      enzyme.yield %dx, %dy_out : f64, f32
    }
    enzyme.yield
  } <{activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>], function_type = (f64, f32) -> f64}>
  func.func @split_mixed(%x: f64, %y: f32, %dy: f64) -> (f64, f64, f32) {
    %value, %tape = enzyme.autodiff_split_mode.primal @mixed(%x, %y) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64, f32) -> (f64, !enzyme.Tape)
    %dx, %dy_out = enzyme.autodiff_split_mode.reverse @mixed(%dy, %tape) <{
      activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_active>]
    }> : (f64, !enzyme.Tape) -> (f64, f32)
    return %value, %dx, %dy_out : f64, f64, f32
  }
}

// CHECK-LABEL: func.func @split_mixed(%arg0: f64, %arg1: f32, %arg2: f64) -> (f64, f64, f32) {
// CHECK: %[[P:.*]]:3 = call @mixed_rule_primal(%arg0, %arg1) : (f64, f32) -> (f64, f64, f32)
// CHECK: %[[R:.*]]:2 = call @mixed_rule_reverse(%arg2, %[[P]]#1, %[[P]]#2) : (f64, f64, f32) -> (f64, f32)
// CHECK: return %[[P]]#0, %[[R]]#0, %[[R]]#1 : f64, f64, f32
