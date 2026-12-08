module{
  func.func @flux(%arg0: memref<?xf64>, %arg1: memref<?xf64>, %arg2: i32, %arg3: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 0.39999999999999991 : f64
    %cst_1 = arith.constant 1.000000e+00 : f64
    %0 = affine.load %arg0[0] : memref<?xf64>
    %1 = arith.divf %cst_1, %0 : f64
    %2 = affine.load %arg0[4] : memref<?xf64>
    %3 = arith.mulf %1, %cst : f64
    %4 = affine.load %arg0[1] : memref<?xf64>
    %5 = arith.mulf %4, %4 : f64
    %6 = affine.load %arg0[2] : memref<?xf64>
    %7 = arith.mulf %6, %6 : f64
    %8 = arith.addf %5, %7 : f64
    %9 = affine.load %arg0[3] : memref<?xf64>
    %10 = arith.mulf %9, %9 : f64
    %11 = arith.addf %8, %10 : f64
    %12 = arith.mulf %3, %11 : f64
    %13 = arith.subf %2, %12 : f64
    %14 = arith.mulf %13, %cst_0 : f64
    %15 = arith.cmpi eq, %arg2, %c0_i32 : i32
    scf.if %15 {
      %16 = affine.load %arg0[1] : memref<?xf64>
      affine.store %16, %arg3[0] : memref<?xf64>
      %17 = affine.load %arg0[1] : memref<?xf64>
      %18 = arith.mulf %1, %17 : f64
      %19 = arith.mulf %18, %17 : f64
      %20 = arith.addf %19, %14 : f64
      affine.store %20, %arg3[1] : memref<?xf64>
      %21 = affine.load %arg0[1] : memref<?xf64>
      %22 = arith.mulf %1, %21 : f64
      %23 = affine.load %arg0[2] : memref<?xf64>
      %24 = arith.mulf %22, %23 : f64
      affine.store %24, %arg3[2] : memref<?xf64>
      %25 = affine.load %arg0[1] : memref<?xf64>
      %26 = arith.mulf %1, %25 : f64
      %27 = affine.load %arg0[3] : memref<?xf64>
      %28 = arith.mulf %26, %27 : f64
      affine.store %28, %arg3[3] : memref<?xf64>
      %29 = affine.load %arg0[1] : memref<?xf64>
      %30 = arith.mulf %1, %29 : f64
      %31 = affine.load %arg0[4] : memref<?xf64>
      %32 = arith.addf %31, %14 : f64
      %33 = arith.mulf %30, %32 : f64
      affine.store %33, %arg3[4] : memref<?xf64>
    } else {
      %16 = arith.cmpi eq, %arg2, %c1_i32 : i32
      scf.if %16 {
        %17 = affine.load %arg0[2] : memref<?xf64>
        affine.store %17, %arg3[0] : memref<?xf64>
        %18 = affine.load %arg0[2] : memref<?xf64>
        %19 = arith.mulf %1, %18 : f64
        %20 = affine.load %arg0[1] : memref<?xf64>
        %21 = arith.mulf %19, %20 : f64
        affine.store %21, %arg3[1] : memref<?xf64>
        %22 = affine.load %arg0[2] : memref<?xf64>
        %23 = arith.mulf %1, %22 : f64
        %24 = arith.mulf %23, %22 : f64
        %25 = arith.addf %24, %14 : f64
        affine.store %25, %arg3[2] : memref<?xf64>
        %26 = affine.load %arg0[2] : memref<?xf64>
        %27 = arith.mulf %1, %26 : f64
        %28 = affine.load %arg0[3] : memref<?xf64>
        %29 = arith.mulf %27, %28 : f64
        affine.store %29, %arg3[3] : memref<?xf64>
        %30 = affine.load %arg0[2] : memref<?xf64>
        %31 = arith.mulf %1, %30 : f64
        %32 = affine.load %arg0[4] : memref<?xf64>
        %33 = arith.addf %32, %14 : f64
        %34 = arith.mulf %31, %33 : f64
        affine.store %34, %arg3[4] : memref<?xf64>
      } else {
        %17 = affine.load %arg0[3] : memref<?xf64>
        affine.store %17, %arg3[0] : memref<?xf64>
        %18 = affine.load %arg0[3] : memref<?xf64>
        %19 = arith.mulf %1, %18 : f64
        %20 = affine.load %arg0[1] : memref<?xf64>
        %21 = arith.mulf %19, %20 : f64
        affine.store %21, %arg3[1] : memref<?xf64>
        %22 = affine.load %arg0[3] : memref<?xf64>
        %23 = arith.mulf %1, %22 : f64
        %24 = affine.load %arg0[2] : memref<?xf64>
        %25 = arith.mulf %23, %24 : f64
        affine.store %25, %arg3[2] : memref<?xf64>
        %26 = affine.load %arg0[3] : memref<?xf64>
        %27 = arith.mulf %1, %26 : f64
        %28 = arith.mulf %27, %26 : f64
        %29 = arith.addf %28, %14 : f64
        affine.store %29, %arg3[3] : memref<?xf64>
        %30 = affine.load %arg0[3] : memref<?xf64>
        %31 = arith.mulf %1, %30 : f64
        %32 = affine.load %arg0[4] : memref<?xf64>
        %33 = arith.addf %32, %14 : f64
        %34 = arith.mulf %31, %33 : f64
        affine.store %34, %arg3[4] : memref<?xf64>
      }
    }
    return
  }
  func.func @maxEigenvalue(%arg0: memref<?xf64>, %arg1: memref<?xf64>, %arg2: i32, %arg3: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 0.39999999999999991 : f64
    %cst_1 = arith.constant 1.400000e+00 : f64
    %cst_2 = arith.constant 1.000000e+00 : f64
    %0 = affine.load %arg0[0] : memref<?xf64>
    %1 = arith.divf %cst_2, %0 : f64
    %2 = affine.load %arg0[4] : memref<?xf64>
    %3 = arith.mulf %1, %cst : f64
    %4 = affine.load %arg0[1] : memref<?xf64>
    %5 = arith.mulf %4, %4 : f64
    %6 = affine.load %arg0[2] : memref<?xf64>
    %7 = arith.mulf %6, %6 : f64
    %8 = arith.addf %5, %7 : f64
    %9 = affine.load %arg0[3] : memref<?xf64>
    %10 = arith.mulf %9, %9 : f64
    %11 = arith.addf %8, %10 : f64
    %12 = arith.mulf %3, %11 : f64
    %13 = arith.subf %2, %12 : f64
    %14 = arith.mulf %13, %cst_0 : f64
    %15 = arith.mulf %14, %cst_1 : f64
    %16 = arith.mulf %15, %1 : f64
    %17 = arith.cmpi eq, %arg2, %c0_i32 : i32
    scf.if %17 {
      %18 = affine.load %arg0[1] : memref<?xf64>
      %19 = arith.mulf %18, %1 : f64
      %20 = arith.addf %19, %16 : f64
      %21 = math.absf %20 : f64
      %22 = arith.subf %19, %16 : f64
      %23 = math.absf %22 : f64
      %24 = func.call @fmax(%21, %23) : (f64, f64) -> f64
      affine.store %24, %arg3[0] : memref<?xf64>
    } else {
      %18 = arith.cmpi eq, %arg2, %c1_i32 : i32
      scf.if %18 {
        %19 = affine.load %arg0[2] : memref<?xf64>
        %20 = arith.mulf %19, %1 : f64
        %21 = arith.addf %20, %16 : f64
        %22 = math.absf %21 : f64
        %23 = arith.subf %20, %16 : f64
        %24 = math.absf %23 : f64
        %25 = func.call @fmax(%22, %24) : (f64, f64) -> f64
        affine.store %25, %arg3[0] : memref<?xf64>
      } else {
        %19 = affine.load %arg0[3] : memref<?xf64>
        %20 = arith.mulf %19, %1 : f64
        %21 = arith.addf %20, %16 : f64
        %22 = math.absf %21 : f64
        %23 = arith.subf %20, %16 : f64
        %24 = math.absf %23 : f64
        %25 = func.call @fmax(%22, %24) : (f64, f64) -> f64
        affine.store %25, %arg3[0] : memref<?xf64>
      }
    }
    return
  }
  func.func private @fmax(f64, f64) -> f64 attributes {llvm.linkage = #llvm.linkage<external>}
}
