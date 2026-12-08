module {
  memref.global "public" @CCZ4mu : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4b : memref<1xi32> = dense<0>
  memref.global "public" @CCZ4f : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4eta : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4s : memref<1xi32> = dense<0>
  memref.global "public" @CCZ4k3 : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4k2 : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4k1 : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4c : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4itau : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4LapseType : memref<1xi32> = dense<0>
  memref.global "public" @SecondOrder : memref<1xi8> = dense<0>
  memref.global "public" @CCZ4GLMd : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4GLMc : memref<1xf64> = dense<0.000000e+00>
  memref.global "public" @CCZ4e : memref<1xf64> = dense<0.000000e+00>
  func.func private @maxEigenvalueStateless(%arg0: memref<?xf64>, %arg1: memref<?xf64>, %arg2: i32, %arg3: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %cst = arith.constant 1.000000e+00 : f64
    %cst_0 = arith.constant 1.4142135623730951 : f64
    %0 = arith.index_cast %arg2 : i32 to index
    %1 = affine.load %arg0[0] : memref<?xf64>
    %2 = affine.load %arg0[3] : memref<?xf64>
    %3 = call @fmin(%1, %2) : (f64, f64) -> f64
    %4 = affine.load %arg0[5] : memref<?xf64>
    %5 = call @fmin(%3, %4) : (f64, f64) -> f64
    %6 = affine.load %arg0[16] : memref<?xf64>
    %7 = call @fmax(%cst, %6) : (f64, f64) -> f64
    %8 = affine.load %arg0[24] : memref<?xf64>
    %9 = math.powf %8, %cst : f64
    %10 = call @fmax(%cst, %9) : (f64, f64) -> f64
    %11 = arith.mulf %7, %10 : f64
    %12 = math.sqrt %5 : f64
    %13 = arith.divf %11, %12 : f64
    %14 = memref.get_global @CCZ4e : memref<1xf64>
    %15 = affine.load %14[0] : memref<1xf64>
    %16 = call @fmax(%cst_0, %15) : (f64, f64) -> f64
    %17 = memref.get_global @CCZ4GLMc : memref<1xf64>
    %18 = affine.load %17[0] : memref<1xf64>
    %19 = arith.divf %18, %13 : f64
    %20 = memref.get_global @CCZ4GLMd : memref<1xf64>
    %21 = affine.load %20[0] : memref<1xf64>
    %22 = arith.divf %21, %13 : f64
    %23 = call @fmax(%19, %22) : (f64, f64) -> f64
    %24 = call @fmax(%16, %23) : (f64, f64) -> f64
    %25 = arith.mulf %13, %24 : f64
    %26 = affine.load %arg0[symbol(%0) + 17] : memref<?xf64>
    %27 = arith.negf %25 : f64
    %28 = arith.subf %27, %26 : f64
    %29 = math.absf %28 : f64
    %30 = call @fmax(%cst, %29) : (f64, f64) -> f64
    %31 = arith.subf %25, %26 : f64
    %32 = math.absf %31 : f64
    %33 = call @fmax(%30, %32) : (f64, f64) -> f64
    affine.store %33, %arg3[0] : memref<?xf64>
    return
  }
  func.func private @fmin(f64, f64) -> f64 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @fmax(f64, f64) -> f64 attributes {llvm.linkage = #llvm.linkage<external>}
  func.func private @volumetricSourceStateless(%arg0: memref<?xf64>, %arg1: memref<?xf64>, %arg2: f64, %arg3: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %cst = arith.constant -1.000000e+00 : f64
    %c30_i32 = arith.constant 30 : i32
    %c20_i32 = arith.constant 20 : i32
    %c17_i32 = arith.constant 17 : i32
    %c13_i32 = arith.constant 13 : i32
    %cst_0 = arith.constant 6.000000e+00 : f64
    %cst_1 = arith.constant 0.66666666666666663 : f64
    %cst_2 = arith.constant -2.000000e+00 : f64
    %cst_3 = arith.constant 3.000000e+00 : f64
    %cst_4 = arith.constant 5.000000e-01 : f64
    %cst_5 = arith.constant 1.000000e-02 : f64
    %cst_6 = arith.constant 0.33333333333333331 : f64
    %cst_7 = arith.constant 2.000000e+00 : f64
    %cst_8 = arith.constant 1.000000e+00 : f64
    %cst_9 = arith.constant 0.000000e+00 : f64
    %cst_10 = arith.constant 1.000000e-04 : f64
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i8 = arith.constant 0 : i8
    %c25 = arith.constant 25 : index
    %alloca = memref.alloca() : memref<3xf64>
    %alloca_11 = memref.alloca() : memref<3x3x3xf64>
    %alloca_12 = memref.alloca() : memref<3x3xf64>
    %alloca_13 = memref.alloca() : memref<3xf64>
    %alloca_14 = memref.alloca() : memref<3xf64>
    %alloca_15 = memref.alloca() : memref<3xf64>
    %alloca_16 = memref.alloca() : memref<3xf64>
    %alloca_17 = memref.alloca() : memref<3x3xf64>
    %alloca_18 = memref.alloca() : memref<3x3xf64>
    %alloca_19 = memref.alloca() : memref<3xf64>
    %alloca_20 = memref.alloca() : memref<3x3xf64>
    %alloca_21 = memref.alloca() : memref<3x3xf64>
    %alloca_22 = memref.alloca() : memref<3x3xf64>
    %alloca_23 = memref.alloca() : memref<3x3xf64>
    %alloca_24 = memref.alloca() : memref<3xf64>
    %alloca_25 = memref.alloca() : memref<3xf64>
    %alloca_26 = memref.alloca() : memref<3x3x3xf64>
    %alloca_27 = memref.alloca() : memref<3x3x3xf64>
    %alloca_28 = memref.alloca() : memref<3xf64>
    %alloca_29 = memref.alloca() : memref<3x3x3xf64>
    %alloca_30 = memref.alloca() : memref<3x3x3xf64>
    %alloca_31 = memref.alloca() : memref<3x3xf64>
    %alloca_32 = memref.alloca() : memref<3x3xf64>
    %alloca_33 = memref.alloca() : memref<3x3xf64>
    %alloca_34 = memref.alloca() : memref<3x3xf64>
    %alloca_35 = memref.alloca() : memref<3x3xf64>
    %0 = memref.get_global @SecondOrder : memref<1xi8>
    %1 = affine.load %0[0] : memref<1xi8>
    %2 = arith.cmpi eq, %1, %c0_i8 : i8
    %3 = arith.extui %2 : i1 to i32
    %4 = affine.load %arg0[16] : memref<?xf64>
    %5 = call @fmax(%cst_10, %4) : (f64, f64) -> f64
    %6 = memref.get_global @CCZ4LapseType : memref<1xi32>
    %7 = affine.load %6[0] : memref<1xi32>
    %8 = arith.cmpi eq, %7, %c0_i32 : i32
    %9:2 = scf.if %8 -> (f64, f64) {
      scf.yield %cst_9, %cst_8 : f64, f64
    } else {
      %433 = arith.cmpi eq, %7, %c1_i32 : i32
      %434:2 = scf.if %433 -> (f64, f64) {
        %435 = arith.divf %cst_7, %5 : f64
        %436 = arith.negf %435 : f64
        %437 = arith.divf %436, %5 : f64
        scf.yield %437, %435 : f64, f64
      } else {
        scf.yield %cst_9, %cst_9 : f64, f64
      }
      scf.yield %434#0, %434#1 : f64, f64
    }
    %10 = affine.load %arg0[0] : memref<?xf64>
    affine.store %10, %alloca_35[0, 0] : memref<3x3xf64>
    %11 = affine.load %arg0[1] : memref<?xf64>
    affine.store %11, %alloca_35[0, 1] : memref<3x3xf64>
    %12 = affine.load %arg0[2] : memref<?xf64>
    affine.store %12, %alloca_35[0, 2] : memref<3x3xf64>
    %13 = affine.load %arg0[1] : memref<?xf64>
    affine.store %13, %alloca_35[1, 0] : memref<3x3xf64>
    %14 = affine.load %arg0[3] : memref<?xf64>
    affine.store %14, %alloca_35[1, 1] : memref<3x3xf64>
    %15 = affine.load %arg0[4] : memref<?xf64>
    affine.store %15, %alloca_35[1, 2] : memref<3x3xf64>
    %16 = affine.load %arg0[2] : memref<?xf64>
    affine.store %16, %alloca_35[2, 0] : memref<3x3xf64>
    %17 = affine.load %arg0[4] : memref<?xf64>
    affine.store %17, %alloca_35[2, 1] : memref<3x3xf64>
    %18 = affine.load %arg0[5] : memref<?xf64>
    affine.store %18, %alloca_35[2, 2] : memref<3x3xf64>
    %19 = affine.load %arg0[0] : memref<?xf64>
    %20 = affine.load %arg0[3] : memref<?xf64>
    %21 = arith.mulf %19, %20 : f64
    %22 = affine.load %arg0[5] : memref<?xf64>
    %23 = arith.mulf %21, %22 : f64
    %24 = affine.load %arg0[4] : memref<?xf64>
    %25 = arith.mulf %19, %24 : f64
    %26 = arith.mulf %25, %24 : f64
    %27 = arith.subf %23, %26 : f64
    %28 = affine.load %arg0[1] : memref<?xf64>
    %29 = arith.mulf %28, %28 : f64
    %30 = arith.mulf %29, %22 : f64
    %31 = arith.subf %27, %30 : f64
    %32 = arith.mulf %28, %cst_7 : f64
    %33 = affine.load %arg0[2] : memref<?xf64>
    %34 = arith.mulf %32, %33 : f64
    %35 = arith.mulf %34, %24 : f64
    %36 = arith.addf %31, %35 : f64
    %37 = arith.mulf %33, %33 : f64
    %38 = arith.mulf %37, %20 : f64
    %39 = arith.subf %36, %38 : f64
    %40 = arith.divf %cst_8, %39 : f64
    %41 = arith.mulf %28, %22 : f64
    %42 = arith.mulf %33, %24 : f64
    %43 = arith.subf %41, %42 : f64
    %44 = arith.negf %43 : f64
    %45 = arith.mulf %44, %40 : f64
    %46 = arith.negf %28 : f64
    %47 = arith.mulf %46, %24 : f64
    %48 = arith.mulf %33, %20 : f64
    %49 = arith.addf %47, %48 : f64
    %50 = arith.negf %49 : f64
    %51 = arith.mulf %50, %40 : f64
    %52 = arith.mulf %33, %28 : f64
    %53 = arith.subf %25, %52 : f64
    %54 = arith.negf %53 : f64
    %55 = arith.mulf %54, %40 : f64
    %56 = arith.mulf %20, %22 : f64
    %57 = arith.mulf %24, %24 : f64
    %58 = arith.subf %56, %57 : f64
    %59 = arith.mulf %58, %40 : f64
    affine.store %59, %alloca_34[0, 0] : memref<3x3xf64>
    affine.store %45, %alloca_34[0, 1] : memref<3x3xf64>
    affine.store %51, %alloca_34[0, 2] : memref<3x3xf64>
    affine.store %45, %alloca_34[1, 0] : memref<3x3xf64>
    %60 = affine.load %arg0[0] : memref<?xf64>
    %61 = affine.load %arg0[5] : memref<?xf64>
    %62 = arith.mulf %60, %61 : f64
    %63 = affine.load %arg0[2] : memref<?xf64>
    %64 = arith.mulf %63, %63 : f64
    %65 = arith.subf %62, %64 : f64
    %66 = arith.mulf %65, %40 : f64
    affine.store %66, %alloca_34[1, 1] : memref<3x3xf64>
    affine.store %55, %alloca_34[1, 2] : memref<3x3xf64>
    affine.store %51, %alloca_34[2, 0] : memref<3x3xf64>
    affine.store %55, %alloca_34[2, 1] : memref<3x3xf64>
    %67 = affine.load %arg0[0] : memref<?xf64>
    %68 = affine.load %arg0[3] : memref<?xf64>
    %69 = arith.mulf %67, %68 : f64
    %70 = affine.load %arg0[1] : memref<?xf64>
    %71 = arith.mulf %70, %70 : f64
    %72 = arith.subf %69, %71 : f64
    %73 = arith.mulf %72, %40 : f64
    affine.store %73, %alloca_34[2, 2] : memref<3x3xf64>
    %74 = affine.load %arg0[6] : memref<?xf64>
    affine.store %74, %alloca_33[0, 0] : memref<3x3xf64>
    %75 = affine.load %arg0[7] : memref<?xf64>
    affine.store %75, %alloca_33[0, 1] : memref<3x3xf64>
    %76 = affine.load %arg0[8] : memref<?xf64>
    affine.store %76, %alloca_33[0, 2] : memref<3x3xf64>
    %77 = affine.load %arg0[7] : memref<?xf64>
    affine.store %77, %alloca_33[1, 0] : memref<3x3xf64>
    %78 = affine.load %arg0[9] : memref<?xf64>
    affine.store %78, %alloca_33[1, 1] : memref<3x3xf64>
    %79 = affine.load %arg0[10] : memref<?xf64>
    affine.store %79, %alloca_33[1, 2] : memref<3x3xf64>
    %80 = affine.load %arg0[8] : memref<?xf64>
    affine.store %80, %alloca_33[2, 0] : memref<3x3xf64>
    %81 = affine.load %arg0[10] : memref<?xf64>
    affine.store %81, %alloca_33[2, 1] : memref<3x3xf64>
    %82 = affine.load %arg0[11] : memref<?xf64>
    affine.store %82, %alloca_33[2, 2] : memref<3x3xf64>
    %83 = arith.mulf %59, %74 : f64
    %84 = arith.mulf %66, %78 : f64
    %85 = arith.addf %83, %84 : f64
    %86 = arith.mulf %73, %82 : f64
    %87 = arith.addf %85, %86 : f64
    %88 = arith.mulf %45, %75 : f64
    %89 = arith.mulf %51, %76 : f64
    %90 = arith.addf %88, %89 : f64
    %91 = arith.mulf %55, %79 : f64
    %92 = arith.addf %90, %91 : f64
    %93 = arith.mulf %92, %cst_7 : f64
    %94 = arith.addf %87, %93 : f64
    %95 = arith.mulf %94, %cst_6 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        %433 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
        %434 = arith.mulf %95, %433 : f64
        %435 = memref.load %alloca_33[%arg4, %arg5] : memref<3x3xf64>
        %436 = arith.subf %435, %434 : f64
        memref.store %436, %alloca_33[%arg4, %arg5] : memref<3x3xf64>
        memref.store %436, %alloca_33[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        memref.store %cst_9, %alloca_32[%arg4, %arg5] : memref<3x3xf64>
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        scf.for %arg6 = %c0 to %c3 step %c1 {
          %433 = memref.load %alloca_34[%arg4, %arg6] : memref<3x3xf64>
          %434 = memref.load %alloca_33[%arg6, %arg5] : memref<3x3xf64>
          %435 = arith.mulf %433, %434 : f64
          %436 = memref.load %alloca_32[%arg4, %arg5] : memref<3x3xf64>
          %437 = arith.addf %436, %435 : f64
          memref.store %437, %alloca_32[%arg4, %arg5] : memref<3x3xf64>
        }
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        memref.store %cst_9, %alloca_31[%arg4, %arg5] : memref<3x3xf64>
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        scf.for %arg6 = %c0 to %c3 step %c1 {
          %434 = memref.load %alloca_34[%arg4, %arg6] : memref<3x3xf64>
          %435 = memref.load %alloca_32[%arg5, %arg6] : memref<3x3xf64>
          %436 = arith.mulf %434, %435 : f64
          %437 = memref.load %alloca_31[%arg4, %arg5] : memref<3x3xf64>
          %438 = arith.addf %437, %436 : f64
          memref.store %438, %alloca_31[%arg4, %arg5] : memref<3x3xf64>
        }
        %433 = memref.load %alloca_31[%arg4, %arg5] : memref<3x3xf64>
        memref.store %433, %alloca_31[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    %96 = affine.load %arg0[12] : memref<?xf64>
    %97 = affine.load %arg0[37] : memref<?xf64>
    affine.store %97, %alloca_30[0, 0, 0] : memref<3x3x3xf64>
    %98 = affine.load %arg0[38] : memref<?xf64>
    affine.store %98, %alloca_30[0, 0, 1] : memref<3x3x3xf64>
    %99 = affine.load %arg0[39] : memref<?xf64>
    affine.store %99, %alloca_30[0, 0, 2] : memref<3x3x3xf64>
    %100 = affine.load %arg0[38] : memref<?xf64>
    affine.store %100, %alloca_30[0, 1, 0] : memref<3x3x3xf64>
    %101 = affine.load %arg0[40] : memref<?xf64>
    affine.store %101, %alloca_30[0, 1, 1] : memref<3x3x3xf64>
    %102 = affine.load %arg0[41] : memref<?xf64>
    affine.store %102, %alloca_30[0, 1, 2] : memref<3x3x3xf64>
    %103 = affine.load %arg0[39] : memref<?xf64>
    affine.store %103, %alloca_30[0, 2, 0] : memref<3x3x3xf64>
    %104 = affine.load %arg0[41] : memref<?xf64>
    affine.store %104, %alloca_30[0, 2, 1] : memref<3x3x3xf64>
    %105 = affine.load %arg0[42] : memref<?xf64>
    affine.store %105, %alloca_30[0, 2, 2] : memref<3x3x3xf64>
    %106 = affine.load %arg0[43] : memref<?xf64>
    affine.store %106, %alloca_30[1, 0, 0] : memref<3x3x3xf64>
    %107 = affine.load %arg0[44] : memref<?xf64>
    affine.store %107, %alloca_30[1, 0, 1] : memref<3x3x3xf64>
    %108 = affine.load %arg0[45] : memref<?xf64>
    affine.store %108, %alloca_30[1, 0, 2] : memref<3x3x3xf64>
    %109 = affine.load %arg0[44] : memref<?xf64>
    affine.store %109, %alloca_30[1, 1, 0] : memref<3x3x3xf64>
    %110 = affine.load %arg0[46] : memref<?xf64>
    affine.store %110, %alloca_30[1, 1, 1] : memref<3x3x3xf64>
    %111 = affine.load %arg0[47] : memref<?xf64>
    affine.store %111, %alloca_30[1, 1, 2] : memref<3x3x3xf64>
    %112 = affine.load %arg0[45] : memref<?xf64>
    affine.store %112, %alloca_30[1, 2, 0] : memref<3x3x3xf64>
    %113 = affine.load %arg0[47] : memref<?xf64>
    affine.store %113, %alloca_30[1, 2, 1] : memref<3x3x3xf64>
    %114 = affine.load %arg0[48] : memref<?xf64>
    affine.store %114, %alloca_30[1, 2, 2] : memref<3x3x3xf64>
    %115 = affine.load %arg0[49] : memref<?xf64>
    affine.store %115, %alloca_30[2, 0, 0] : memref<3x3x3xf64>
    %116 = affine.load %arg0[50] : memref<?xf64>
    affine.store %116, %alloca_30[2, 0, 1] : memref<3x3x3xf64>
    %117 = affine.load %arg0[51] : memref<?xf64>
    affine.store %117, %alloca_30[2, 0, 2] : memref<3x3x3xf64>
    %118 = affine.load %arg0[50] : memref<?xf64>
    affine.store %118, %alloca_30[2, 1, 0] : memref<3x3x3xf64>
    %119 = affine.load %arg0[52] : memref<?xf64>
    affine.store %119, %alloca_30[2, 1, 1] : memref<3x3x3xf64>
    %120 = affine.load %arg0[53] : memref<?xf64>
    affine.store %120, %alloca_30[2, 1, 2] : memref<3x3x3xf64>
    %121 = affine.load %arg0[51] : memref<?xf64>
    affine.store %121, %alloca_30[2, 2, 0] : memref<3x3x3xf64>
    %122 = affine.load %arg0[53] : memref<?xf64>
    affine.store %122, %alloca_30[2, 2, 1] : memref<3x3x3xf64>
    %123 = affine.load %arg0[54] : memref<?xf64>
    affine.store %123, %alloca_30[2, 2, 2] : memref<3x3x3xf64>
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        scf.for %arg6 = %c0 to %c3 step %c1 {
          memref.store %cst_9, %alloca_29[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
        }
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        scf.for %arg6 = %arg5 to %c3 step %c1 {
          scf.for %arg7 = %c0 to %c3 step %c1 {
            %433 = memref.load %alloca_34[%arg5, %arg7] : memref<3x3xf64>
            scf.for %arg8 = %c0 to %c3 step %c1 {
              %434 = memref.load %alloca_34[%arg6, %arg8] : memref<3x3xf64>
              %435 = arith.mulf %433, %434 : f64
              %436 = memref.load %alloca_30[%arg4, %arg7, %arg8] : memref<3x3x3xf64>
              %437 = arith.mulf %435, %436 : f64
              %438 = memref.load %alloca_29[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
              %439 = arith.addf %438, %437 : f64
              memref.store %439, %alloca_29[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
            }
          }
        }
      }
    }
    %124 = affine.load %arg0[24] : memref<?xf64>
    %125 = math.powf %124, %cst_8 : f64
    %126 = call @fmax(%cst_5, %125) : (f64, f64) -> f64
    %127 = arith.mulf %126, %126 : f64
    %128 = math.powf %126, %cst_8 : f64
    %129 = affine.load %arg0[55] : memref<?xf64>
    affine.store %129, %alloca_28[0] : memref<3xf64>
    %130 = affine.load %arg0[56] : memref<?xf64>
    affine.store %130, %alloca_28[1] : memref<3xf64>
    %131 = affine.load %arg0[57] : memref<?xf64>
    affine.store %131, %alloca_28[2] : memref<3xf64>
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        scf.for %arg6 = %c0 to %c3 step %c1 {
          memref.store %cst_9, %alloca_27[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          memref.store %cst_9, %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
        }
      }
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        scf.for %arg6 = %c0 to %c3 step %c1 {
          %433 = memref.load %alloca_30[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          %434 = memref.load %alloca_30[%arg5, %arg4, %arg6] : memref<3x3x3xf64>
          %435 = arith.addf %433, %434 : f64
          %436 = memref.load %alloca_30[%arg6, %arg4, %arg5] : memref<3x3x3xf64>
          %437 = arith.subf %435, %436 : f64
          memref.store %437, %alloca_27[%arg6, %arg4, %arg5] : memref<3x3x3xf64>
          memref.store %437, %alloca_27[%arg6, %arg5, %arg4] : memref<3x3x3xf64>
        }
        scf.for %arg6 = %c0 to %c3 step %c1 {
          scf.for %arg7 = %c0 to %c3 step %c1 {
            %434 = memref.load %alloca_34[%arg6, %arg7] : memref<3x3xf64>
            %435 = memref.load %alloca_27[%arg7, %arg4, %arg5] : memref<3x3x3xf64>
            %436 = arith.mulf %434, %435 : f64
            %437 = memref.load %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
            %438 = arith.addf %437, %436 : f64
            memref.store %438, %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          }
          %433 = memref.load %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          memref.store %433, %alloca_26[%arg5, %arg4, %arg6] : memref<3x3x3xf64>
        }
      }
    }
    %132 = affine.load %arg0[13] : memref<?xf64>
    affine.store %132, %alloca_25[0] : memref<3xf64>
    %133 = affine.load %arg0[14] : memref<?xf64>
    affine.store %133, %alloca_25[1] : memref<3xf64>
    %134 = affine.load %arg0[15] : memref<?xf64>
    affine.store %134, %alloca_25[2] : memref<3xf64>
    %135 = arith.mulf %59, %129 : f64
    %136 = arith.mulf %135, %129 : f64
    %137 = arith.mulf %66, %130 : f64
    %138 = arith.mulf %137, %130 : f64
    %139 = arith.addf %136, %138 : f64
    %140 = arith.mulf %73, %131 : f64
    %141 = arith.mulf %140, %131 : f64
    %142 = arith.addf %139, %141 : f64
    %143 = arith.mulf %45, %129 : f64
    %144 = arith.mulf %143, %130 : f64
    %145 = arith.mulf %51, %129 : f64
    %146 = arith.mulf %145, %131 : f64
    %147 = arith.addf %144, %146 : f64
    %148 = arith.mulf %55, %130 : f64
    %149 = arith.mulf %148, %131 : f64
    %150 = arith.addf %147, %149 : f64
    %151 = arith.mulf %150, %cst_7 : f64
    %152 = arith.addf %142, %151 : f64
    %153 = scf.for %arg4 = %c0 to %c3 step %c1 iter_args(%arg5 = %cst_9) -> (f64) {
      %433 = memref.load %alloca_28[%arg4] : memref<3xf64>
      %434 = memref.load %alloca_26[%c0, %c0, %arg4] : memref<3x3x3xf64>
      %435 = arith.mulf %59, %434 : f64
      %436 = memref.load %alloca_26[%c1, %c1, %arg4] : memref<3x3x3xf64>
      %437 = arith.mulf %66, %436 : f64
      %438 = arith.addf %435, %437 : f64
      %439 = memref.load %alloca_26[%c2, %c2, %arg4] : memref<3x3x3xf64>
      %440 = arith.mulf %73, %439 : f64
      %441 = arith.addf %438, %440 : f64
      %442 = memref.load %alloca_26[%c0, %c1, %arg4] : memref<3x3x3xf64>
      %443 = arith.mulf %45, %442 : f64
      %444 = memref.load %alloca_26[%c0, %c2, %arg4] : memref<3x3x3xf64>
      %445 = arith.mulf %51, %444 : f64
      %446 = arith.addf %443, %445 : f64
      %447 = memref.load %alloca_26[%c1, %c2, %arg4] : memref<3x3x3xf64>
      %448 = arith.mulf %55, %447 : f64
      %449 = arith.addf %446, %448 : f64
      %450 = arith.mulf %449, %cst_7 : f64
      %451 = arith.addf %441, %450 : f64
      %452 = arith.mulf %433, %451 : f64
      %453 = arith.addf %arg5, %452 : f64
      scf.yield %453 : f64
    }
    %154 = affine.load %arg0[25] : memref<?xf64>
    affine.store %154, %alloca_24[0] : memref<3xf64>
    %155 = affine.load %arg0[26] : memref<?xf64>
    affine.store %155, %alloca_24[1] : memref<3xf64>
    %156 = affine.load %arg0[27] : memref<?xf64>
    affine.store %156, %alloca_24[2] : memref<3xf64>
    %157 = scf.for %arg4 = %c0 to %c3 step %c1 iter_args(%arg5 = %cst_9) -> (f64) {
      %433 = memref.load %alloca_24[%arg4] : memref<3xf64>
      %434 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %arg5) -> (f64) {
        %435 = memref.load %alloca_34[%arg4, %arg6] : memref<3x3xf64>
        %436 = arith.mulf %435, %433 : f64
        %437 = memref.load %alloca_28[%arg6] : memref<3xf64>
        %438 = arith.mulf %436, %437 : f64
        %439 = arith.addf %arg7, %438 : f64
        scf.yield %439 : f64
      }
      scf.yield %434 : f64
    }
    %158 = arith.divf %cst_8, %128 : f64
    %159 = arith.mulf %158, %158 : f64
    %160 = arith.mulf %159, %cst_9 : f64
    %161 = arith.subf %cst_9, %160 : f64
    %162 = arith.mulf %159, %cst_7 : f64
    %163 = arith.subf %cst_9, %162 : f64
    %164 = arith.mulf %163, %152 : f64
    %165 = arith.mulf %158, %153 : f64
    %166 = arith.subf %164, %165 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = memref.load %alloca_28[%arg4] : memref<3xf64>
      %434 = memref.load %alloca_28[%arg4] : memref<3xf64>
      %435 = arith.mulf %161, %434 : f64
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        %436 = memref.load %alloca_28[%arg5] : memref<3xf64>
        %437 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
        %438:4 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_9, %arg8 = %cst_9, %arg9 = %cst_9, %arg10 = %cst_9) -> (f64, f64, f64, f64) {
          %450 = memref.load %alloca_25[%arg6] : memref<3xf64>
          %451 = memref.load %alloca_30[%arg6, %arg4, %arg5] : memref<3x3x3xf64>
          %452 = arith.mulf %450, %451 : f64
          %453 = arith.addf %arg10, %452 : f64
          %454 = memref.load %alloca_28[%arg6] : memref<3xf64>
          %455 = memref.load %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          %456 = arith.mulf %454, %455 : f64
          %457 = arith.addf %arg9, %456 : f64
          %458 = memref.load %alloca_26[%c0, %c0, %arg6] : memref<3x3x3xf64>
          %459 = arith.mulf %59, %458 : f64
          %460 = memref.load %alloca_26[%c1, %c1, %arg6] : memref<3x3x3xf64>
          %461 = arith.mulf %66, %460 : f64
          %462 = arith.addf %459, %461 : f64
          %463 = memref.load %alloca_26[%c2, %c2, %arg6] : memref<3x3x3xf64>
          %464 = arith.mulf %73, %463 : f64
          %465 = arith.addf %462, %464 : f64
          %466 = memref.load %alloca_26[%c0, %c1, %arg6] : memref<3x3x3xf64>
          %467 = arith.mulf %45, %466 : f64
          %468 = memref.load %alloca_26[%c0, %c2, %arg6] : memref<3x3x3xf64>
          %469 = arith.mulf %51, %468 : f64
          %470 = arith.addf %467, %469 : f64
          %471 = memref.load %alloca_26[%c1, %c2, %arg6] : memref<3x3x3xf64>
          %472 = arith.mulf %55, %471 : f64
          %473 = arith.addf %470, %472 : f64
          %474 = arith.mulf %473, %cst_7 : f64
          %475 = arith.addf %465, %474 : f64
          %476 = arith.subf %450, %475 : f64
          %477 = memref.load %alloca_35[%arg4, %arg6] : memref<3x3xf64>
          %478 = arith.mulf %477, %436 : f64
          %479 = memref.load %alloca_35[%arg5, %arg6] : memref<3x3xf64>
          %480 = arith.mulf %479, %433 : f64
          %481 = arith.addf %478, %480 : f64
          %482 = arith.mulf %437, %454 : f64
          %483 = arith.subf %481, %482 : f64
          %484 = arith.mulf %476, %483 : f64
          %485 = arith.addf %arg8, %484 : f64
          %486 = scf.for %arg11 = %c0 to %c3 step %c1 iter_args(%arg12 = %arg7) -> (f64) {
            %487 = memref.load %alloca_26[%arg11, %arg4, %arg6] : memref<3x3x3xf64>
            %488 = memref.load %alloca_26[%arg11, %arg5, %arg6] : memref<3x3x3xf64>
            %489 = memref.load %alloca_27[%arg6, %arg11, %arg5] : memref<3x3x3xf64>
            %490 = scf.for %arg13 = %c0 to %c3 step %c1 iter_args(%arg14 = %arg12) -> (f64) {
              %491 = memref.load %alloca_34[%arg11, %arg13] : memref<3x3xf64>
              %492 = memref.load %alloca_27[%arg5, %arg6, %arg13] : memref<3x3x3xf64>
              %493 = arith.mulf %487, %492 : f64
              %494 = memref.load %alloca_27[%arg4, %arg6, %arg13] : memref<3x3x3xf64>
              %495 = arith.mulf %488, %494 : f64
              %496 = arith.addf %493, %495 : f64
              %497 = memref.load %alloca_26[%arg4, %arg13, %arg6] : memref<3x3x3xf64>
              %498 = arith.mulf %497, %489 : f64
              %499 = arith.addf %496, %498 : f64
              %500 = arith.mulf %491, %499 : f64
              %501 = arith.addf %arg14, %500 : f64
              scf.yield %501 : f64
            }
            scf.yield %490 : f64
          }
          scf.yield %486, %485, %457, %453 : f64, f64, f64, f64
        }
        %439 = memref.load %alloca_28[%arg5] : memref<3xf64>
        %440 = arith.mulf %435, %439 : f64
        %441 = arith.addf %440, %438#3 : f64
        %442 = arith.mulf %158, %438#2 : f64
        %443 = arith.subf %441, %442 : f64
        %444 = arith.mulf %158, %438#1 : f64
        %445 = arith.addf %443, %444 : f64
        %446 = arith.addf %445, %438#0 : f64
        %447 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
        %448 = arith.mulf %166, %447 : f64
        %449 = arith.addf %446, %448 : f64
        memref.store %449, %alloca_23[%arg4, %arg5] : memref<3x3xf64>
        memref.store %449, %alloca_23[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    %167 = affine.load %alloca_23[0, 0] : memref<3x3xf64>
    %168 = arith.mulf %59, %167 : f64
    %169 = affine.load %alloca_23[1, 1] : memref<3x3xf64>
    %170 = arith.mulf %66, %169 : f64
    %171 = arith.addf %168, %170 : f64
    %172 = affine.load %alloca_23[2, 2] : memref<3x3xf64>
    %173 = arith.mulf %73, %172 : f64
    %174 = arith.addf %171, %173 : f64
    %175 = affine.load %alloca_23[0, 1] : memref<3x3xf64>
    %176 = arith.mulf %45, %175 : f64
    %177 = affine.load %alloca_23[0, 2] : memref<3x3xf64>
    %178 = arith.mulf %51, %177 : f64
    %179 = arith.addf %176, %178 : f64
    %180 = affine.load %alloca_23[1, 2] : memref<3x3xf64>
    %181 = arith.mulf %55, %180 : f64
    %182 = arith.addf %179, %181 : f64
    %183 = arith.mulf %182, %cst_7 : f64
    %184 = arith.addf %174, %183 : f64
    %185 = arith.mulf %127, %184 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %c0 to %c3 step %c1 {
        memref.store %cst_9, %alloca_22[%arg4, %arg5] : memref<3x3xf64>
      }
    }
    %186 = arith.mulf %5, %cst_9 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = memref.load %alloca_28[%arg4] : memref<3xf64>
      %434 = memref.load %alloca_24[%arg4] : memref<3xf64>
      %435 = arith.mulf %186, %434 : f64
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        %436 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_9) -> (f64) {
          %449 = memref.load %alloca_26[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          %450 = memref.load %alloca_24[%arg6] : memref<3xf64>
          %451 = arith.mulf %449, %450 : f64
          %452 = arith.addf %arg7, %451 : f64
          scf.yield %452 : f64
        }
        %437 = memref.load %alloca_24[%arg5] : memref<3xf64>
        %438 = arith.mulf %433, %437 : f64
        %439 = memref.load %alloca_28[%arg5] : memref<3xf64>
        %440 = arith.mulf %439, %434 : f64
        %441 = arith.addf %438, %440 : f64
        %442 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
        %443 = arith.mulf %157, %442 : f64
        %444 = arith.subf %441, %443 : f64
        %445 = arith.mulf %158, %444 : f64
        %446 = arith.mulf %435, %437 : f64
        %447 = arith.addf %445, %446 : f64
        %448 = arith.subf %447, %436 : f64
        memref.store %448, %alloca_22[%arg4, %arg5] : memref<3x3xf64>
        memref.store %448, %alloca_22[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    %187 = affine.load %alloca_22[0, 0] : memref<3x3xf64>
    %188 = arith.mulf %59, %187 : f64
    %189 = affine.load %alloca_22[1, 1] : memref<3x3xf64>
    %190 = arith.mulf %66, %189 : f64
    %191 = arith.addf %188, %190 : f64
    %192 = affine.load %alloca_22[2, 2] : memref<3x3xf64>
    %193 = arith.mulf %73, %192 : f64
    %194 = arith.addf %191, %193 : f64
    %195 = affine.load %alloca_22[0, 1] : memref<3x3xf64>
    %196 = arith.mulf %45, %195 : f64
    %197 = affine.load %alloca_22[0, 2] : memref<3x3xf64>
    %198 = arith.mulf %51, %197 : f64
    %199 = arith.addf %196, %198 : f64
    %200 = affine.load %alloca_22[1, 2] : memref<3x3xf64>
    %201 = arith.mulf %55, %200 : f64
    %202 = arith.addf %199, %201 : f64
    %203 = arith.mulf %202, %cst_7 : f64
    %204 = arith.addf %194, %203 : f64
    %205 = arith.mulf %127, %204 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        %433 = memref.load %alloca_23[%arg4, %arg5] : memref<3x3xf64>
        %434 = arith.mulf %5, %433 : f64
        %435 = memref.load %alloca_22[%arg4, %arg5] : memref<3x3xf64>
        %436 = arith.subf %434, %435 : f64
        memref.store %436, %alloca_21[%arg4, %arg5] : memref<3x3xf64>
        memref.store %436, %alloca_21[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    %206 = arith.mulf %5, %184 : f64
    %207 = arith.subf %206, %204 : f64
    %208 = arith.mulf %207, %cst_6 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      scf.for %arg5 = %arg4 to %c3 step %c1 {
        %433 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
        %434 = arith.mulf %208, %433 : f64
        %435 = memref.load %alloca_21[%arg4, %arg5] : memref<3x3xf64>
        %436 = arith.subf %435, %434 : f64
        memref.store %436, %alloca_21[%arg4, %arg5] : memref<3x3xf64>
        memref.store %436, %alloca_21[%arg5, %arg4] : memref<3x3xf64>
      }
    }
    %209 = affine.load %arg0[28] : memref<?xf64>
    affine.store %209, %alloca_20[0, 0] : memref<3x3xf64>
    %210 = affine.load %arg0[29] : memref<?xf64>
    affine.store %210, %alloca_20[0, 1] : memref<3x3xf64>
    %211 = affine.load %arg0[30] : memref<?xf64>
    affine.store %211, %alloca_20[0, 2] : memref<3x3xf64>
    %212 = affine.load %arg0[31] : memref<?xf64>
    affine.store %212, %alloca_20[1, 0] : memref<3x3xf64>
    %213 = affine.load %arg0[32] : memref<?xf64>
    affine.store %213, %alloca_20[1, 1] : memref<3x3xf64>
    %214 = affine.load %arg0[33] : memref<?xf64>
    affine.store %214, %alloca_20[1, 2] : memref<3x3xf64>
    %215 = affine.load %arg0[34] : memref<?xf64>
    affine.store %215, %alloca_20[2, 0] : memref<3x3xf64>
    %216 = affine.load %arg0[35] : memref<?xf64>
    affine.store %216, %alloca_20[2, 1] : memref<3x3xf64>
    %217 = affine.load %arg0[36] : memref<?xf64>
    affine.store %217, %alloca_20[2, 2] : memref<3x3xf64>
    %218 = arith.addf %209, %213 : f64
    %219 = arith.addf %218, %217 : f64
    %220 = affine.load %arg0[17] : memref<?xf64>
    affine.store %220, %alloca_19[0] : memref<3xf64>
    %221 = affine.load %arg0[18] : memref<?xf64>
    affine.store %221, %alloca_19[1] : memref<3xf64>
    %222 = affine.load %arg0[19] : memref<?xf64>
    affine.store %222, %alloca_19[2] : memref<3xf64>
    %223 = arith.mulf %5, %cst_2 : f64
    %224 = memref.get_global @CCZ4itau : memref<1xf64>
    %225 = arith.subf %39, %cst_8 : f64
    %226 = arith.sitofp %3 : i32 to f64
    %227 = arith.mulf %226, %cst_7 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = arith.cmpi slt, %arg4, %c3 : index
      scf.if %433 {
        %434 = affine.load %224[0] : memref<1xf64>
        %435 = arith.mulf %434, %225 : f64
        scf.for %arg5 = %arg4 to %c3 step %c1 {
          %436 = memref.load %alloca_33[%arg4, %arg5] : memref<3x3xf64>
          %437 = arith.mulf %223, %436 : f64
          %438 = memref.load %alloca_35[%arg4, %arg5] : memref<3x3xf64>
          %439 = arith.mulf %435, %438 : f64
          %440 = arith.subf %437, %439 : f64
          %441 = arith.mulf %438, %cst_1 : f64
          %442 = arith.mulf %441, %219 : f64
          %443 = arith.subf %440, %442 : f64
          memref.store %443, %alloca_18[%arg4, %arg5] : memref<3x3xf64>
          %444:2 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_9, %arg8 = %443) -> (f64, f64) {
            %448 = memref.load %alloca_35[%arg6, %arg4] : memref<3x3xf64>
            %449 = memref.load %alloca_20[%arg5, %arg6] : memref<3x3xf64>
            %450 = arith.mulf %448, %449 : f64
            %451 = memref.load %alloca_35[%arg6, %arg5] : memref<3x3xf64>
            %452 = memref.load %alloca_20[%arg4, %arg6] : memref<3x3xf64>
            %453 = arith.mulf %451, %452 : f64
            %454 = arith.addf %450, %453 : f64
            %455 = arith.addf %arg8, %454 : f64
            memref.store %455, %alloca_18[%arg4, %arg5] : memref<3x3xf64>
            %456 = memref.load %alloca_19[%arg6] : memref<3xf64>
            %457 = memref.load %alloca_30[%arg6, %arg4, %arg5] : memref<3x3x3xf64>
            %458 = arith.mulf %456, %457 : f64
            %459 = arith.addf %arg7, %458 : f64
            scf.yield %459, %455 : f64, f64
          }
          %445 = arith.mulf %227, %444#0 : f64
          %446 = memref.load %alloca_18[%arg4, %arg5] : memref<3x3xf64>
          %447 = arith.addf %446, %445 : f64
          memref.store %447, %alloca_18[%arg4, %arg5] : memref<3x3xf64>
        }
      }
    }
    %228 = affine.load %arg0[23] : memref<?xf64>
    %229 = arith.mulf %96, %cst_7 : f64
    %230 = memref.get_global @CCZ4c : memref<1xf64>
    %231 = arith.mulf %5, %cst_2 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = arith.cmpi slt, %arg4, %c3 : index
      scf.if %433 {
        %434 = affine.load %230[0] : memref<1xf64>
        %435 = arith.mulf %229, %434 : f64
        %436 = arith.subf %228, %435 : f64
        scf.for %arg5 = %arg4 to %c3 step %c1 {
          %437 = memref.load %alloca_21[%arg4, %arg5] : memref<3x3xf64>
          %438 = arith.mulf %127, %437 : f64
          %439 = memref.load %alloca_33[%arg4, %arg5] : memref<3x3xf64>
          %440 = arith.mulf %5, %439 : f64
          %441 = arith.mulf %440, %436 : f64
          %442 = arith.addf %438, %441 : f64
          %443 = arith.mulf %439, %cst_1 : f64
          %444 = arith.mulf %443, %219 : f64
          %445 = arith.subf %442, %444 : f64
          memref.store %445, %alloca_17[%arg4, %arg5] : memref<3x3xf64>
          %446 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %445) -> (f64) {
            %447 = memref.load %alloca_33[%arg4, %arg6] : memref<3x3xf64>
            %448 = arith.mulf %231, %447 : f64
            %449 = memref.load %alloca_32[%arg6, %arg5] : memref<3x3xf64>
            %450 = arith.mulf %448, %449 : f64
            %451 = memref.load %alloca_33[%arg6, %arg4] : memref<3x3xf64>
            %452 = memref.load %alloca_20[%arg5, %arg6] : memref<3x3xf64>
            %453 = arith.mulf %451, %452 : f64
            %454 = arith.addf %450, %453 : f64
            %455 = memref.load %alloca_33[%arg6, %arg5] : memref<3x3xf64>
            %456 = memref.load %alloca_20[%arg4, %arg6] : memref<3x3xf64>
            %457 = arith.mulf %455, %456 : f64
            %458 = arith.addf %454, %457 : f64
            %459 = arith.addf %arg7, %458 : f64
            memref.store %459, %alloca_17[%arg4, %arg5] : memref<3x3xf64>
            scf.yield %459 : f64
          }
        }
      }
    }
    %232 = arith.negf %205 : f64
    %233 = arith.mulf %228, %228 : f64
    %234 = arith.addf %185, %233 : f64
    %235 = memref.get_global @CCZ4c : memref<1xf64>
    %236 = affine.load %235[0] : memref<1xf64>
    %237 = arith.mulf %236, %cst_7 : f64
    %238 = arith.mulf %237, %96 : f64
    %239 = arith.mulf %238, %228 : f64
    %240 = arith.subf %234, %239 : f64
    %241 = arith.mulf %5, %240 : f64
    %242 = arith.addf %232, %241 : f64
    %243 = memref.get_global @CCZ4k1 : memref<1xf64>
    %244 = affine.load %243[0] : memref<1xf64>
    %245 = arith.mulf %244, %cst_3 : f64
    %246 = memref.get_global @CCZ4k2 : memref<1xf64>
    %247 = affine.load %246[0] : memref<1xf64>
    %248 = arith.addf %247, %cst_8 : f64
    %249 = arith.mulf %245, %248 : f64
    %250 = arith.mulf %249, %96 : f64
    %251 = arith.subf %242, %250 : f64
    %252 = arith.sitofp %3 : i32 to f64
    %253 = arith.mulf %220, %129 : f64
    %254 = arith.mulf %221, %130 : f64
    %255 = arith.addf %253, %254 : f64
    %256 = arith.mulf %222, %131 : f64
    %257 = arith.addf %255, %256 : f64
    %258 = arith.mulf %252, %257 : f64
    %259 = arith.mulf %5, %228 : f64
    %260 = arith.subf %259, %219 : f64
    %261 = arith.mulf %260, %cst_6 : f64
    %262 = arith.mulf %261, %128 : f64
    %263 = arith.addf %258, %262 : f64
    %264 = arith.negf %5 : f64
    %265 = arith.mulf %264, %5 : f64
    %266 = arith.mulf %265, %9#1 : f64
    %267 = arith.subf %228, %238 : f64
    %268 = arith.mulf %266, %267 : f64
    %269 = arith.mulf %220, %154 : f64
    %270 = arith.mulf %221, %155 : f64
    %271 = arith.addf %269, %270 : f64
    %272 = arith.mulf %222, %156 : f64
    %273 = arith.addf %271, %272 : f64
    %274 = arith.mulf %252, %273 : f64
    %275 = arith.addf %268, %274 : f64
    %276 = affine.load %alloca_33[0, 0] : memref<3x3xf64>
    %277 = affine.load %alloca_31[0, 0] : memref<3x3xf64>
    %278 = arith.mulf %276, %277 : f64
    %279 = affine.load %alloca_33[1, 1] : memref<3x3xf64>
    %280 = affine.load %alloca_31[1, 1] : memref<3x3xf64>
    %281 = arith.mulf %279, %280 : f64
    %282 = arith.addf %278, %281 : f64
    %283 = affine.load %alloca_33[2, 2] : memref<3x3xf64>
    %284 = affine.load %alloca_31[2, 2] : memref<3x3xf64>
    %285 = arith.mulf %283, %284 : f64
    %286 = arith.addf %282, %285 : f64
    %287 = affine.load %alloca_33[0, 1] : memref<3x3xf64>
    %288 = affine.load %alloca_31[0, 1] : memref<3x3xf64>
    %289 = arith.mulf %287, %288 : f64
    %290 = affine.load %alloca_33[0, 2] : memref<3x3xf64>
    %291 = affine.load %alloca_31[0, 2] : memref<3x3xf64>
    %292 = arith.mulf %290, %291 : f64
    %293 = arith.addf %289, %292 : f64
    %294 = affine.load %alloca_33[1, 2] : memref<3x3xf64>
    %295 = affine.load %alloca_31[1, 2] : memref<3x3xf64>
    %296 = arith.mulf %294, %295 : f64
    %297 = arith.addf %293, %296 : f64
    %298 = arith.mulf %297, %cst_7 : f64
    %299 = arith.addf %286, %298 : f64
    %300 = arith.mulf %5, %cst_4 : f64
    %301 = memref.get_global @CCZ4e : memref<1xf64>
    %302 = affine.load %301[0] : memref<1xf64>
    %303 = arith.mulf %300, %302 : f64
    %304 = arith.mulf %303, %302 : f64
    %305 = arith.subf %185, %299 : f64
    %306 = arith.mulf %228, %cst_1 : f64
    %307 = arith.mulf %306, %228 : f64
    %308 = arith.addf %305, %307 : f64
    %309 = arith.mulf %304, %308 : f64
    %310 = arith.mulf %5, %236 : f64
    %311 = arith.mulf %310, %96 : f64
    %312 = arith.mulf %311, %228 : f64
    %313 = arith.subf %309, %312 : f64
    %314 = arith.addf %247, %cst_7 : f64
    %315 = arith.mulf %244, %314 : f64
    %316 = arith.mulf %315, %96 : f64
    %317 = arith.subf %313, %316 : f64
    %318 = arith.mulf %127, %cst_4 : f64
    %319 = affine.load %alloca_26[0, 0, 0] : memref<3x3x3xf64>
    %320 = arith.mulf %59, %319 : f64
    %321 = affine.load %alloca_26[1, 1, 0] : memref<3x3x3xf64>
    %322 = arith.mulf %66, %321 : f64
    %323 = arith.addf %320, %322 : f64
    %324 = affine.load %alloca_26[2, 2, 0] : memref<3x3x3xf64>
    %325 = arith.mulf %73, %324 : f64
    %326 = arith.addf %323, %325 : f64
    %327 = affine.load %alloca_26[0, 1, 0] : memref<3x3x3xf64>
    %328 = arith.mulf %45, %327 : f64
    %329 = affine.load %alloca_26[0, 2, 0] : memref<3x3x3xf64>
    %330 = arith.mulf %51, %329 : f64
    %331 = arith.addf %328, %330 : f64
    %332 = affine.load %alloca_26[1, 2, 0] : memref<3x3x3xf64>
    %333 = arith.mulf %55, %332 : f64
    %334 = arith.addf %331, %333 : f64
    %335 = arith.mulf %334, %cst_7 : f64
    %336 = arith.addf %326, %335 : f64
    %337 = arith.subf %132, %336 : f64
    %338 = arith.mulf %318, %337 : f64
    %339 = arith.mulf %338, %154 : f64
    %340 = affine.load %alloca_26[0, 0, 1] : memref<3x3x3xf64>
    %341 = arith.mulf %59, %340 : f64
    %342 = affine.load %alloca_26[1, 1, 1] : memref<3x3x3xf64>
    %343 = arith.mulf %66, %342 : f64
    %344 = arith.addf %341, %343 : f64
    %345 = affine.load %alloca_26[2, 2, 1] : memref<3x3x3xf64>
    %346 = arith.mulf %73, %345 : f64
    %347 = arith.addf %344, %346 : f64
    %348 = affine.load %alloca_26[0, 1, 1] : memref<3x3x3xf64>
    %349 = arith.mulf %45, %348 : f64
    %350 = affine.load %alloca_26[0, 2, 1] : memref<3x3x3xf64>
    %351 = arith.mulf %51, %350 : f64
    %352 = arith.addf %349, %351 : f64
    %353 = affine.load %alloca_26[1, 2, 1] : memref<3x3x3xf64>
    %354 = arith.mulf %55, %353 : f64
    %355 = arith.addf %352, %354 : f64
    %356 = arith.mulf %355, %cst_7 : f64
    %357 = arith.addf %347, %356 : f64
    %358 = arith.subf %133, %357 : f64
    %359 = arith.mulf %318, %358 : f64
    %360 = arith.mulf %359, %155 : f64
    %361 = arith.addf %339, %360 : f64
    %362 = affine.load %alloca_26[0, 0, 2] : memref<3x3x3xf64>
    %363 = arith.mulf %59, %362 : f64
    %364 = affine.load %alloca_26[1, 1, 2] : memref<3x3x3xf64>
    %365 = arith.mulf %66, %364 : f64
    %366 = arith.addf %363, %365 : f64
    %367 = affine.load %alloca_26[2, 2, 2] : memref<3x3x3xf64>
    %368 = arith.mulf %73, %367 : f64
    %369 = arith.addf %366, %368 : f64
    %370 = affine.load %alloca_26[0, 1, 2] : memref<3x3x3xf64>
    %371 = arith.mulf %45, %370 : f64
    %372 = affine.load %alloca_26[0, 2, 2] : memref<3x3x3xf64>
    %373 = arith.mulf %51, %372 : f64
    %374 = arith.addf %371, %373 : f64
    %375 = affine.load %alloca_26[1, 2, 2] : memref<3x3x3xf64>
    %376 = arith.mulf %55, %375 : f64
    %377 = arith.addf %374, %376 : f64
    %378 = arith.mulf %377, %cst_7 : f64
    %379 = arith.addf %369, %378 : f64
    %380 = arith.subf %134, %379 : f64
    %381 = arith.mulf %318, %380 : f64
    %382 = arith.mulf %381, %156 : f64
    %383 = arith.addf %361, %382 : f64
    %384 = arith.subf %317, %383 : f64
    %385 = arith.mulf %5, %cst_7 : f64
    %386 = arith.mulf %219, %cst_1 : f64
    %387 = memref.get_global @CCZ4k3 : memref<1xf64>
    %388 = arith.mulf %5, %cst_1 : f64
    %389 = arith.mulf %388, %228 : f64
    %390 = arith.mulf %96, %cst_7 : f64
    %391 = arith.mulf %5, %cst_0 : f64
    %392 = arith.mulf %391, %158 : f64
    %393 = arith.mulf %5, %cst_7 : f64
    %394 = arith.mulf %252, %cst_7 : f64
    %395 = memref.get_global @CCZ4s : memref<1xi32>
    %396 = memref.load %387[%c0] : memref<1xf64>
    %397 = affine.load %243[0] : memref<1xf64>
    %398 = arith.addf %389, %397 : f64
    %399 = memref.load %395[%c0] : memref<1xi32>
    %400 = arith.sitofp %399 : i32 to f64
    %401 = arith.mulf %394, %400 : f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433:6 = scf.for %arg5 = %c0 to %c3 step %c1 iter_args(%arg6 = %cst_9, %arg7 = %cst_9, %arg8 = %cst_9, %arg9 = %cst_9, %arg10 = %cst_9, %arg11 = %cst_9) -> (f64, f64, f64, f64, f64, f64) {
        %484 = memref.load %alloca_26[%c0, %c0, %arg5] : memref<3x3x3xf64>
        %485 = arith.mulf %59, %484 : f64
        %486 = memref.load %alloca_26[%c1, %c1, %arg5] : memref<3x3x3xf64>
        %487 = arith.mulf %66, %486 : f64
        %488 = arith.addf %485, %487 : f64
        %489 = memref.load %alloca_26[%c2, %c2, %arg5] : memref<3x3x3xf64>
        %490 = arith.mulf %73, %489 : f64
        %491 = arith.addf %488, %490 : f64
        %492 = memref.load %alloca_26[%c0, %c1, %arg5] : memref<3x3x3xf64>
        %493 = arith.mulf %45, %492 : f64
        %494 = memref.load %alloca_26[%c0, %c2, %arg5] : memref<3x3x3xf64>
        %495 = arith.mulf %51, %494 : f64
        %496 = arith.addf %493, %495 : f64
        %497 = memref.load %alloca_26[%c1, %c2, %arg5] : memref<3x3x3xf64>
        %498 = arith.mulf %55, %497 : f64
        %499 = arith.addf %496, %498 : f64
        %500 = arith.mulf %499, %cst_7 : f64
        %501 = arith.addf %491, %500 : f64
        %502 = memref.load %alloca_20[%arg5, %arg4] : memref<3x3xf64>
        %503 = arith.mulf %501, %502 : f64
        %504 = arith.addf %arg11, %503 : f64
        %505 = memref.load %alloca_34[%arg4, %arg5] : memref<3x3xf64>
        %506 = memref.load %alloca_24[%arg5] : memref<3xf64>
        %507 = arith.mulf %505, %506 : f64
        %508 = arith.addf %arg10, %507 : f64
        %509 = memref.load %alloca_25[%arg5] : memref<3xf64>
        %510 = arith.subf %509, %501 : f64
        %511 = arith.mulf %510, %502 : f64
        %512 = arith.addf %arg9, %511 : f64
        %513 = memref.load %alloca_31[%arg4, %arg5] : memref<3x3xf64>
        %514 = arith.mulf %513, %506 : f64
        %515 = arith.addf %arg8, %514 : f64
        %516 = memref.load %alloca_28[%arg5] : memref<3xf64>
        %517 = arith.mulf %513, %516 : f64
        %518 = arith.addf %arg7, %517 : f64
        %519 = memref.load %alloca_29[%arg5, %c0, %c0] : memref<3x3x3xf64>
        %520 = arith.mulf %519, %276 : f64
        %521 = memref.load %alloca_29[%arg5, %c1, %c1] : memref<3x3x3xf64>
        %522 = arith.mulf %521, %279 : f64
        %523 = arith.addf %520, %522 : f64
        %524 = memref.load %alloca_29[%arg5, %c2, %c2] : memref<3x3x3xf64>
        %525 = arith.mulf %524, %283 : f64
        %526 = arith.addf %523, %525 : f64
        %527 = memref.load %alloca_29[%arg5, %c0, %c1] : memref<3x3x3xf64>
        %528 = arith.mulf %527, %287 : f64
        %529 = memref.load %alloca_29[%arg5, %c0, %c2] : memref<3x3x3xf64>
        %530 = arith.mulf %529, %290 : f64
        %531 = arith.addf %528, %530 : f64
        %532 = memref.load %alloca_29[%arg5, %c1, %c2] : memref<3x3x3xf64>
        %533 = arith.mulf %532, %294 : f64
        %534 = arith.addf %531, %533 : f64
        %535 = arith.mulf %534, %cst_7 : f64
        %536 = arith.addf %526, %535 : f64
        %537 = arith.mulf %385, %536 : f64
        %538 = arith.mulf %505, %537 : f64
        %539 = arith.addf %arg6, %538 : f64
        scf.yield %539, %518, %515, %512, %508, %504 : f64, f64, f64, f64, f64, f64
      }
      %434 = memref.load %alloca_26[%c0, %c0, %arg4] : memref<3x3x3xf64>
      %435 = arith.mulf %434, %277 : f64
      %436 = memref.load %alloca_26[%c1, %c1, %arg4] : memref<3x3x3xf64>
      %437 = arith.mulf %436, %280 : f64
      %438 = arith.addf %435, %437 : f64
      %439 = memref.load %alloca_26[%c2, %c2, %arg4] : memref<3x3x3xf64>
      %440 = arith.mulf %439, %284 : f64
      %441 = arith.addf %438, %440 : f64
      %442 = memref.load %alloca_26[%c0, %c1, %arg4] : memref<3x3x3xf64>
      %443 = arith.mulf %442, %288 : f64
      %444 = memref.load %alloca_26[%c0, %c2, %arg4] : memref<3x3x3xf64>
      %445 = arith.mulf %444, %291 : f64
      %446 = arith.addf %443, %445 : f64
      %447 = memref.load %alloca_26[%c1, %c2, %arg4] : memref<3x3x3xf64>
      %448 = arith.mulf %447, %295 : f64
      %449 = arith.addf %446, %448 : f64
      %450 = arith.mulf %449, %cst_7 : f64
      %451 = arith.addf %441, %450 : f64
      %452 = arith.mulf %59, %434 : f64
      %453 = arith.mulf %66, %436 : f64
      %454 = arith.addf %452, %453 : f64
      %455 = arith.mulf %73, %439 : f64
      %456 = arith.addf %454, %455 : f64
      %457 = arith.mulf %45, %442 : f64
      %458 = arith.mulf %51, %444 : f64
      %459 = arith.addf %457, %458 : f64
      %460 = arith.mulf %55, %447 : f64
      %461 = arith.addf %459, %460 : f64
      %462 = arith.mulf %461, %cst_7 : f64
      %463 = arith.addf %456, %462 : f64
      %464 = memref.load %alloca_25[%arg4] : memref<3xf64>
      %465 = arith.subf %464, %463 : f64
      %466 = arith.mulf %396, %465 : f64
      %467 = arith.addf %463, %466 : f64
      %468 = arith.mulf %386, %467 : f64
      %469 = arith.mulf %398, %465 : f64
      %470 = arith.subf %468, %469 : f64
      %471 = arith.subf %470, %433#5 : f64
      %472 = arith.mulf %390, %433#4 : f64
      %473 = arith.subf %471, %472 : f64
      %474 = arith.mulf %396, %433#3 : f64
      %475 = arith.subf %473, %474 : f64
      %476 = arith.mulf %433#2, %cst_7 : f64
      %477 = arith.subf %475, %476 : f64
      %478 = arith.mulf %392, %433#1 : f64
      %479 = arith.subf %477, %478 : f64
      %480 = arith.mulf %393, %451 : f64
      %481 = arith.addf %479, %480 : f64
      %482 = arith.mulf %401, %433#0 : f64
      %483 = arith.subf %481, %482 : f64
      memref.store %483, %alloca_16[%arg4] : memref<3xf64>
    }
    %402 = affine.load %arg0[20] : memref<?xf64>
    affine.store %402, %alloca_15[0] : memref<3xf64>
    %403 = affine.load %arg0[21] : memref<?xf64>
    affine.store %403, %alloca_15[1] : memref<3xf64>
    %404 = affine.load %arg0[22] : memref<?xf64>
    affine.store %404, %alloca_15[2] : memref<3xf64>
    %405 = memref.get_global @CCZ4s : memref<1xi32>
    %406 = memref.get_global @CCZ4eta : memref<1xf64>
    %407 = memref.load %405[%c0] : memref<1xi32>
    %408 = arith.sitofp %407 : i32 to f64
    %409 = memref.load %406[%c0] : memref<1xf64>
    %410 = memref.get_global @CCZ4f : memref<1xf64>
    %411 = memref.get_global @CCZ4b : memref<1xi32>
    %412 = memref.get_global @CCZ4s : memref<1xi32>
    %413 = memref.load %410[%c0] : memref<1xf64>
    %414 = memref.load %411[%c0] : memref<1xi32>
    %415 = arith.muli %414, %3 : i32
    %416 = arith.sitofp %415 : i32 to f64
    %417 = memref.load %412[%c0] : memref<1xi32>
    %418 = arith.sitofp %417 : i32 to f64
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = memref.load %alloca_15[%arg4] : memref<3xf64>
      %434 = arith.mulf %413, %433 : f64
      %435 = memref.load %alloca_20[%c0, %arg4] : memref<3x3xf64>
      %436 = arith.mulf %220, %435 : f64
      %437 = memref.load %alloca_20[%c1, %arg4] : memref<3x3xf64>
      %438 = arith.mulf %221, %437 : f64
      %439 = arith.addf %436, %438 : f64
      %440 = memref.load %alloca_20[%c2, %arg4] : memref<3x3xf64>
      %441 = arith.mulf %222, %440 : f64
      %442 = arith.addf %439, %441 : f64
      %443 = arith.mulf %416, %442 : f64
      %444 = arith.addf %434, %443 : f64
      memref.store %444, %alloca_14[%arg4] : memref<3xf64>
      %445 = arith.mulf %444, %418 : f64
      memref.store %445, %alloca_14[%arg4] : memref<3xf64>
    }
    %419 = affine.load %alloca_18[0, 0] : memref<3x3xf64>
    affine.store %419, %arg3[0] : memref<?xf64>
    %420 = affine.load %alloca_18[0, 1] : memref<3x3xf64>
    affine.store %420, %arg3[1] : memref<?xf64>
    %421 = affine.load %alloca_18[0, 2] : memref<3x3xf64>
    affine.store %421, %arg3[2] : memref<?xf64>
    %422 = affine.load %alloca_18[1, 1] : memref<3x3xf64>
    affine.store %422, %arg3[3] : memref<?xf64>
    %423 = affine.load %alloca_18[1, 2] : memref<3x3xf64>
    affine.store %423, %arg3[4] : memref<?xf64>
    %424 = affine.load %alloca_18[2, 2] : memref<3x3xf64>
    affine.store %424, %arg3[5] : memref<?xf64>
    %425 = affine.load %alloca_17[0, 0] : memref<3x3xf64>
    affine.store %425, %arg3[6] : memref<?xf64>
    %426 = affine.load %alloca_17[0, 1] : memref<3x3xf64>
    affine.store %426, %arg3[7] : memref<?xf64>
    %427 = affine.load %alloca_17[0, 2] : memref<3x3xf64>
    affine.store %427, %arg3[8] : memref<?xf64>
    %428 = affine.load %alloca_17[1, 1] : memref<3x3xf64>
    affine.store %428, %arg3[9] : memref<?xf64>
    %429 = affine.load %alloca_17[1, 2] : memref<3x3xf64>
    affine.store %429, %arg3[10] : memref<?xf64>
    %430 = affine.load %alloca_17[2, 2] : memref<3x3xf64>
    affine.store %430, %arg3[11] : memref<?xf64>
    affine.store %384, %arg3[12] : memref<?xf64>
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = arith.index_cast %arg4 : index to i32
      %434 = arith.addi %433, %c13_i32 : i32
      %435 = arith.index_cast %434 : i32 to index
      %436 = memref.load %alloca_16[%arg4] : memref<3xf64>
      memref.store %436, %arg3[%435] : memref<?xf64>
    }
    affine.store %275, %arg3[16] : memref<?xf64>
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = arith.index_cast %arg4 : index to i32
      %434 = arith.addi %433, %c17_i32 : i32
      %435 = arith.index_cast %434 : i32 to index
      %436 = memref.load %alloca_14[%arg4] : memref<3xf64>
      memref.store %436, %arg3[%435] : memref<?xf64>
    }
    scf.for %arg4 = %c0 to %c3 step %c1 {
      %433 = arith.index_cast %arg4 : index to i32
      %434 = arith.addi %433, %c20_i32 : i32
      %435 = arith.index_cast %434 : i32 to index
      %436 = memref.load %alloca_16[%arg4] : memref<3xf64>
      %437 = memref.load %alloca_15[%arg4] : memref<3xf64>
      %438 = arith.mulf %409, %437 : f64
      %439 = arith.subf %436, %438 : f64
      %440 = arith.mulf %408, %439 : f64
      memref.store %440, %arg3[%435] : memref<?xf64>
    }
    affine.store %251, %arg3[23] : memref<?xf64>
    affine.store %263, %arg3[24] : memref<?xf64>
    %431 = affine.load %0[0] : memref<1xi8>
    %432 = arith.cmpi eq, %431, %c0_i8 : i8
    scf.if %432 {
      %433 = arith.mulf %9#1, %cst_7 : f64
      %434 = arith.mulf %5, %9#0 : f64
      %435 = arith.addf %433, %434 : f64
      %436 = memref.get_global @CCZ4s : memref<1xi32>
      %437 = arith.mulf %5, %cst_7 : f64
      %438 = affine.load %235[0] : memref<1xf64>
      %439 = arith.mulf %438, %cst_7 : f64
      %440 = arith.mulf %439, %96 : f64
      %441 = arith.subf %228, %440 : f64
      %442 = memref.load %436[%c0] : memref<1xi32>
      %443 = arith.sitofp %442 : i32 to f64
      %444 = arith.mulf %443, %5 : f64
      %445 = arith.mulf %444, %9#1 : f64
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = memref.load %alloca_24[%arg4] : memref<3xf64>
        %483 = arith.mulf %264, %482 : f64
        %484 = arith.mulf %483, %435 : f64
        %485 = arith.mulf %484, %441 : f64
        %486 = memref.load %alloca_29[%arg4, %c0, %c0] : memref<3x3x3xf64>
        %487 = arith.mulf %486, %276 : f64
        %488 = memref.load %alloca_29[%arg4, %c1, %c1] : memref<3x3x3xf64>
        %489 = arith.mulf %488, %279 : f64
        %490 = arith.addf %487, %489 : f64
        %491 = memref.load %alloca_29[%arg4, %c2, %c2] : memref<3x3x3xf64>
        %492 = arith.mulf %491, %283 : f64
        %493 = arith.addf %490, %492 : f64
        %494 = memref.load %alloca_29[%arg4, %c0, %c1] : memref<3x3x3xf64>
        %495 = arith.mulf %494, %287 : f64
        %496 = memref.load %alloca_29[%arg4, %c0, %c2] : memref<3x3x3xf64>
        %497 = arith.mulf %496, %290 : f64
        %498 = arith.addf %495, %497 : f64
        %499 = memref.load %alloca_29[%arg4, %c1, %c2] : memref<3x3x3xf64>
        %500 = arith.mulf %499, %294 : f64
        %501 = arith.addf %498, %500 : f64
        %502 = arith.mulf %501, %cst_7 : f64
        %503 = arith.addf %493, %502 : f64
        %504 = arith.mulf %437, %503 : f64
        %505 = arith.mulf %445, %504 : f64
        %506 = arith.addf %485, %505 : f64
        %507 = memref.load %alloca_20[%arg4, %c0] : memref<3x3xf64>
        %508 = arith.mulf %507, %154 : f64
        %509 = arith.addf %506, %508 : f64
        %510 = memref.load %alloca_20[%arg4, %c1] : memref<3x3xf64>
        %511 = arith.mulf %510, %155 : f64
        %512 = arith.addf %509, %511 : f64
        %513 = memref.load %alloca_20[%arg4, %c2] : memref<3x3xf64>
        %514 = arith.mulf %513, %156 : f64
        %515 = arith.addf %512, %514 : f64
        memref.store %515, %alloca_13[%arg4] : memref<3xf64>
      }
      %446 = memref.get_global @CCZ4s : memref<1xi32>
      %447 = memref.get_global @CCZ4b : memref<1xi32>
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = affine.load %446[0] : memref<1xi32>
        %483 = affine.load %447[0] : memref<1xi32>
        %484 = arith.muli %482, %483 : i32
        %485 = arith.sitofp %484 : i32 to f64
        scf.for %arg5 = %c0 to %c3 step %c1 {
          %486 = scf.for %arg6 = %c0 to %c3 step %c1 iter_args(%arg7 = %cst_9) -> (f64) {
            %488 = memref.load %alloca_20[%arg4, %arg6] : memref<3x3xf64>
            %489 = memref.load %alloca_20[%arg6, %arg5] : memref<3x3xf64>
            %490 = arith.mulf %488, %489 : f64
            %491 = arith.addf %arg7, %490 : f64
            scf.yield %491 : f64
          }
          %487 = arith.mulf %485, %486 : f64
          memref.store %487, %alloca_12[%arg4, %arg5] : memref<3x3xf64>
        }
      }
      %448 = arith.mulf %219, %cst_1 : f64
      %449 = arith.mulf %5, %cst_7 : f64
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = memref.load %alloca_24[%arg4] : memref<3xf64>
        %483 = arith.mulf %482, %cst : f64
        %484 = memref.load %alloca_29[%arg4, %c0, %c0] : memref<3x3x3xf64>
        %485 = arith.mulf %484, %276 : f64
        %486 = memref.load %alloca_29[%arg4, %c1, %c1] : memref<3x3x3xf64>
        %487 = arith.mulf %486, %279 : f64
        %488 = arith.addf %485, %487 : f64
        %489 = memref.load %alloca_29[%arg4, %c2, %c2] : memref<3x3x3xf64>
        %490 = arith.mulf %489, %283 : f64
        %491 = arith.addf %488, %490 : f64
        %492 = memref.load %alloca_29[%arg4, %c0, %c1] : memref<3x3x3xf64>
        %493 = arith.mulf %492, %287 : f64
        %494 = memref.load %alloca_29[%arg4, %c0, %c2] : memref<3x3x3xf64>
        %495 = arith.mulf %494, %290 : f64
        %496 = arith.addf %493, %495 : f64
        %497 = memref.load %alloca_29[%arg4, %c1, %c2] : memref<3x3x3xf64>
        %498 = arith.mulf %497, %294 : f64
        %499 = arith.addf %496, %498 : f64
        %500 = arith.mulf %499, %cst_7 : f64
        %501 = arith.addf %491, %500 : f64
        %502 = arith.mulf %449, %501 : f64
        scf.for %arg5 = %c0 to %c3 step %c1 {
          scf.for %arg6 = %arg5 to %c3 step %c1 {
            %503 = scf.for %arg7 = %c0 to %c3 step %c1 iter_args(%arg8 = %cst_9) -> (f64) {
              %514 = memref.load %alloca_30[%arg7, %arg5, %arg6] : memref<3x3x3xf64>
              %515 = memref.load %alloca_20[%arg4, %arg7] : memref<3x3xf64>
              %516 = arith.mulf %514, %515 : f64
              %517 = memref.load %alloca_30[%arg4, %arg7, %arg5] : memref<3x3x3xf64>
              %518 = memref.load %alloca_20[%arg6, %arg7] : memref<3x3xf64>
              %519 = arith.mulf %517, %518 : f64
              %520 = arith.addf %516, %519 : f64
              %521 = memref.load %alloca_30[%arg4, %arg7, %arg6] : memref<3x3x3xf64>
              %522 = memref.load %alloca_20[%arg5, %arg7] : memref<3x3xf64>
              %523 = arith.mulf %521, %522 : f64
              %524 = arith.addf %520, %523 : f64
              %525 = arith.addf %arg8, %524 : f64
              scf.yield %525 : f64
            }
            %504 = memref.load %alloca_33[%arg5, %arg6] : memref<3x3xf64>
            %505 = arith.mulf %483, %504 : f64
            %506 = memref.load %alloca_30[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
            %507 = arith.mulf %448, %506 : f64
            %508 = arith.subf %505, %507 : f64
            %509 = memref.load %alloca_35[%arg5, %arg6] : memref<3x3xf64>
            %510 = arith.mulf %509, %cst_6 : f64
            %511 = arith.mulf %510, %502 : f64
            %512 = arith.subf %508, %511 : f64
            %513 = arith.addf %512, %503 : f64
            memref.store %513, %alloca_11[%arg4, %arg5, %arg6] : memref<3x3x3xf64>
          }
        }
      }
      %450 = arith.divf %cst_6, %158 : f64
      %451 = memref.get_global @CCZ4s : memref<1xi32>
      %452 = arith.mulf %5, %cst_7 : f64
      %453 = memref.load %451[%c0] : memref<1xi32>
      %454 = arith.sitofp %453 : i32 to f64
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = scf.for %arg5 = %c0 to %c3 step %c1 iter_args(%arg6 = %cst_9) -> (f64) {
          %511 = memref.load %alloca_20[%arg4, %arg5] : memref<3x3xf64>
          %512 = memref.load %alloca_28[%arg5] : memref<3xf64>
          %513 = arith.mulf %511, %512 : f64
          %514 = arith.addf %arg6, %513 : f64
          scf.yield %514 : f64
        }
        %483 = memref.load %alloca_24[%arg4] : memref<3xf64>
        %484 = arith.mulf %228, %483 : f64
        %485 = memref.load %alloca_29[%arg4, %c0, %c0] : memref<3x3x3xf64>
        %486 = arith.mulf %485, %276 : f64
        %487 = memref.load %alloca_29[%arg4, %c1, %c1] : memref<3x3x3xf64>
        %488 = arith.mulf %487, %279 : f64
        %489 = arith.addf %486, %488 : f64
        %490 = memref.load %alloca_29[%arg4, %c2, %c2] : memref<3x3x3xf64>
        %491 = arith.mulf %490, %283 : f64
        %492 = arith.addf %489, %491 : f64
        %493 = memref.load %alloca_29[%arg4, %c0, %c1] : memref<3x3x3xf64>
        %494 = arith.mulf %493, %287 : f64
        %495 = memref.load %alloca_29[%arg4, %c0, %c2] : memref<3x3x3xf64>
        %496 = arith.mulf %495, %290 : f64
        %497 = arith.addf %494, %496 : f64
        %498 = memref.load %alloca_29[%arg4, %c1, %c2] : memref<3x3x3xf64>
        %499 = arith.mulf %498, %294 : f64
        %500 = arith.addf %497, %499 : f64
        %501 = arith.mulf %500, %cst_7 : f64
        %502 = arith.addf %492, %501 : f64
        %503 = arith.mulf %452, %502 : f64
        %504 = arith.mulf %454, %503 : f64
        %505 = arith.subf %484, %504 : f64
        %506 = arith.mulf %450, %505 : f64
        %507 = memref.load %alloca_28[%arg4] : memref<3xf64>
        %508 = arith.mulf %261, %507 : f64
        %509 = arith.addf %506, %508 : f64
        %510 = arith.addf %509, %482 : f64
        memref.store %510, %alloca[%arg4] : memref<3xf64>
      }
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = memref.load %alloca_13[%arg4] : memref<3xf64>
        %483 = arith.addi %arg4, %c25 : index
        memref.store %482, %arg3[%483] : memref<?xf64>
      }
      %455 = affine.load %alloca_12[0, 0] : memref<3x3xf64>
      affine.store %455, %arg3[28] : memref<?xf64>
      %456 = affine.load %alloca_12[0, 1] : memref<3x3xf64>
      affine.store %456, %arg3[29] : memref<?xf64>
      %457 = affine.load %alloca_12[0, 2] : memref<3x3xf64>
      affine.store %457, %arg3[30] : memref<?xf64>
      %458 = affine.load %alloca_12[1, 0] : memref<3x3xf64>
      affine.store %458, %arg3[31] : memref<?xf64>
      %459 = affine.load %alloca_12[1, 1] : memref<3x3xf64>
      affine.store %459, %arg3[32] : memref<?xf64>
      %460 = affine.load %alloca_12[1, 2] : memref<3x3xf64>
      affine.store %460, %arg3[33] : memref<?xf64>
      %461 = affine.load %alloca_12[2, 0] : memref<3x3xf64>
      affine.store %461, %arg3[34] : memref<?xf64>
      %462 = affine.load %alloca_12[2, 1] : memref<3x3xf64>
      affine.store %462, %arg3[35] : memref<?xf64>
      %463 = affine.load %alloca_12[2, 2] : memref<3x3xf64>
      affine.store %463, %arg3[36] : memref<?xf64>
      %464 = affine.load %alloca_11[0, 0, 0] : memref<3x3x3xf64>
      affine.store %464, %arg3[37] : memref<?xf64>
      %465 = affine.load %alloca_11[0, 0, 1] : memref<3x3x3xf64>
      affine.store %465, %arg3[38] : memref<?xf64>
      %466 = affine.load %alloca_11[0, 0, 2] : memref<3x3x3xf64>
      affine.store %466, %arg3[39] : memref<?xf64>
      %467 = affine.load %alloca_11[0, 1, 1] : memref<3x3x3xf64>
      affine.store %467, %arg3[40] : memref<?xf64>
      %468 = affine.load %alloca_11[0, 1, 2] : memref<3x3x3xf64>
      affine.store %468, %arg3[41] : memref<?xf64>
      %469 = affine.load %alloca_11[0, 2, 2] : memref<3x3x3xf64>
      affine.store %469, %arg3[42] : memref<?xf64>
      %470 = affine.load %alloca_11[1, 0, 0] : memref<3x3x3xf64>
      affine.store %470, %arg3[43] : memref<?xf64>
      %471 = affine.load %alloca_11[1, 0, 1] : memref<3x3x3xf64>
      affine.store %471, %arg3[44] : memref<?xf64>
      %472 = affine.load %alloca_11[1, 0, 2] : memref<3x3x3xf64>
      affine.store %472, %arg3[45] : memref<?xf64>
      %473 = affine.load %alloca_11[1, 1, 1] : memref<3x3x3xf64>
      affine.store %473, %arg3[46] : memref<?xf64>
      %474 = affine.load %alloca_11[1, 1, 2] : memref<3x3x3xf64>
      affine.store %474, %arg3[47] : memref<?xf64>
      %475 = affine.load %alloca_11[1, 2, 2] : memref<3x3x3xf64>
      affine.store %475, %arg3[48] : memref<?xf64>
      %476 = affine.load %alloca_11[2, 0, 0] : memref<3x3x3xf64>
      affine.store %476, %arg3[49] : memref<?xf64>
      %477 = affine.load %alloca_11[2, 0, 1] : memref<3x3x3xf64>
      affine.store %477, %arg3[50] : memref<?xf64>
      %478 = affine.load %alloca_11[2, 0, 2] : memref<3x3x3xf64>
      affine.store %478, %arg3[51] : memref<?xf64>
      %479 = affine.load %alloca_11[2, 1, 1] : memref<3x3x3xf64>
      affine.store %479, %arg3[52] : memref<?xf64>
      %480 = affine.load %alloca_11[2, 1, 2] : memref<3x3x3xf64>
      affine.store %480, %arg3[53] : memref<?xf64>
      %481 = affine.load %alloca_11[2, 2, 2] : memref<3x3x3xf64>
      affine.store %481, %arg3[54] : memref<?xf64>
      scf.for %arg4 = %c0 to %c3 step %c1 {
        %482 = arith.index_cast %arg4 : index to i32
        %483 = arith.addi %482, %c30_i32 : i32
        %484 = arith.index_cast %483 : i32 to index
        %485 = memref.load %alloca[%arg4] : memref<3xf64>
        %486 = arith.addi %484, %c25 : index
        memref.store %485, %arg3[%486] : memref<?xf64>
      }
    }
    return
  }
  func.func private @nonconservativeProductStateless(%arg0: memref<?xf64>, %arg1: memref<?xf64>, %arg2: memref<?xf64>, %arg3: memref<?xf64>, %arg4: f64, %arg5: f64, %arg6: i32, %arg7: memref<?xf64>) attributes {llvm.linkage = #llvm.linkage<external>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c58 = arith.constant 58 : index
    %c25 = arith.constant 25 : index
    %c33 = arith.constant 33 : index
    %c3 = arith.constant 3 : index
    %c30_i32 = arith.constant 30 : i32
    %cst = arith.constant 4.000000e+00 : f64
    %cst_0 = arith.constant 0.33333333333333331 : f64
    %c20_i32 = arith.constant 20 : i32
    %c17_i32 = arith.constant 17 : i32
    %c13_i32 = arith.constant 13 : i32
    %cst_1 = arith.constant 6.000000e+00 : f64
    %cst_2 = arith.constant 0.66666666666666663 : f64
    %cst_3 = arith.constant 5.000000e-01 : f64
    %cst_4 = arith.constant 1.000000e-02 : f64
    %c25_i32 = arith.constant 25 : i32
    %cst_5 = arith.constant 2.000000e+00 : f64
    %cst_6 = arith.constant 1.000000e+00 : f64
    %cst_7 = arith.constant 0.000000e+00 : f64
    %cst_8 = arith.constant 1.000000e-04 : f64
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %c0_i8 = arith.constant 0 : i8
    %alloca = memref.alloca() : memref<3xf64>
    %alloca_9 = memref.alloca() : memref<3x3x3xf64>
    %alloca_10 = memref.alloca() : memref<3x3xf64>
    %alloca_11 = memref.alloca() : memref<3xf64>
    %alloca_12 = memref.alloca() : memref<3xf64>
    %alloca_13 = memref.alloca() : memref<3xf64>
    %alloca_14 = memref.alloca() : memref<3x3x3xf64>
    %alloca_15 = memref.alloca() : memref<3xf64>
    %alloca_16 = memref.alloca() : memref<3xf64>
    %alloca_17 = memref.alloca() : memref<3x3x3xf64>
    %alloca_18 = memref.alloca() : memref<3x3xf64>
    %alloca_19 = memref.alloca() : memref<3x3xf64>
    %alloca_20 = memref.alloca() : memref<3x3xf64>
    %alloca_21 = memref.alloca() : memref<3x3xf64>
    %alloca_22 = memref.alloca() : memref<3x3x3x3xf64>
    %alloca_23 = memref.alloca() : memref<3x3xf64>
    %alloca_24 = memref.alloca() : memref<3x3xf64>
    %alloca_25 = memref.alloca() : memref<3x3xf64>
    %alloca_26 = memref.alloca() : memref<3x3xf64>
    %alloca_27 = memref.alloca() : memref<58x3xf64>
    %0 = memref.get_global @SecondOrder : memref<1xi8>
    %1 = affine.load %0[0] : memref<1xi8>
    %2 = arith.cmpi eq, %1, %c0_i8 : i8
    %3 = arith.extui %2 : i1 to i32
    %4 = affine.load %arg0[16] : memref<?xf64>
    %5 = call @fmax(%cst_8, %4) : (f64, f64) -> f64
    %6 = arith.mulf %5, %5 : f64
    %7 = memref.get_global @CCZ4LapseType : memref<1xi32>
    %8 = affine.load %7[0] : memref<1xi32>
    %9 = arith.cmpi eq, %8, %c0_i32 : i32
    %10 = scf.if %9 -> (f64) {
      scf.yield %cst_6 : f64
    } else {
      %316 = arith.cmpi eq, %8, %c1_i32 : i32
      %317 = scf.if %316 -> (f64) {
        %318 = arith.divf %cst_5, %5 : f64
        scf.yield %318 : f64
      } else {
        scf.yield %cst_7 : f64
      }
      scf.yield %317 : f64
    }
    scf.for %arg8 = %c0 to %c58 step %c1 {
      scf.for %arg9 = %c0 to %c3 step %c1 {
        memref.store %cst_7, %alloca_27[%arg8, %arg9] : memref<58x3xf64>
      }
    }
    %11 = arith.index_cast %arg6 : i32 to index
    scf.for %arg8 = %c0 to %c25 step %c1 {
      %316 = memref.load %arg1[%arg8] : memref<?xf64>
      memref.store %316, %alloca_27[%arg8, %11] : memref<58x3xf64>
    }
    %12 = arith.index_cast %arg6 : i32 to index
    scf.for %arg8 = %c0 to %c33 step %c1 {
      %316 = arith.index_cast %arg8 : index to i32
      %317 = arith.addi %316, %c25_i32 : i32
      %318 = arith.index_cast %317 : i32 to index
      %319 = arith.addi %arg8, %c25 : index
      %320 = memref.load %arg1[%319] : memref<?xf64>
      memref.store %320, %alloca_27[%318, %12] : memref<58x3xf64>
    }
    %13 = affine.load %arg0[0] : memref<?xf64>
    affine.store %13, %alloca_26[0, 0] : memref<3x3xf64>
    %14 = affine.load %arg0[1] : memref<?xf64>
    affine.store %14, %alloca_26[0, 1] : memref<3x3xf64>
    %15 = affine.load %arg0[2] : memref<?xf64>
    affine.store %15, %alloca_26[0, 2] : memref<3x3xf64>
    %16 = affine.load %arg0[1] : memref<?xf64>
    affine.store %16, %alloca_26[1, 0] : memref<3x3xf64>
    %17 = affine.load %arg0[3] : memref<?xf64>
    affine.store %17, %alloca_26[1, 1] : memref<3x3xf64>
    %18 = affine.load %arg0[4] : memref<?xf64>
    affine.store %18, %alloca_26[1, 2] : memref<3x3xf64>
    %19 = affine.load %arg0[2] : memref<?xf64>
    affine.store %19, %alloca_26[2, 0] : memref<3x3xf64>
    %20 = affine.load %arg0[4] : memref<?xf64>
    affine.store %20, %alloca_26[2, 1] : memref<3x3xf64>
    %21 = affine.load %arg0[5] : memref<?xf64>
    affine.store %21, %alloca_26[2, 2] : memref<3x3xf64>
    %22 = affine.load %arg0[0] : memref<?xf64>
    %23 = affine.load %arg0[3] : memref<?xf64>
    %24 = arith.mulf %22, %23 : f64
    %25 = affine.load %arg0[5] : memref<?xf64>
    %26 = arith.mulf %24, %25 : f64
    %27 = affine.load %arg0[4] : memref<?xf64>
    %28 = arith.mulf %22, %27 : f64
    %29 = arith.mulf %28, %27 : f64
    %30 = arith.subf %26, %29 : f64
    %31 = affine.load %arg0[1] : memref<?xf64>
    %32 = arith.mulf %31, %31 : f64
    %33 = arith.mulf %32, %25 : f64
    %34 = arith.subf %30, %33 : f64
    %35 = arith.mulf %31, %cst_5 : f64
    %36 = affine.load %arg0[2] : memref<?xf64>
    %37 = arith.mulf %35, %36 : f64
    %38 = arith.mulf %37, %27 : f64
    %39 = arith.addf %34, %38 : f64
    %40 = arith.mulf %36, %36 : f64
    %41 = arith.mulf %40, %23 : f64
    %42 = arith.subf %39, %41 : f64
    %43 = arith.divf %cst_6, %42 : f64
    %44 = arith.mulf %31, %25 : f64
    %45 = arith.mulf %36, %27 : f64
    %46 = arith.subf %44, %45 : f64
    %47 = arith.negf %46 : f64
    %48 = arith.mulf %47, %43 : f64
    %49 = arith.negf %31 : f64
    %50 = arith.mulf %49, %27 : f64
    %51 = arith.mulf %36, %23 : f64
    %52 = arith.addf %50, %51 : f64
    %53 = arith.negf %52 : f64
    %54 = arith.mulf %53, %43 : f64
    %55 = arith.mulf %36, %31 : f64
    %56 = arith.subf %28, %55 : f64
    %57 = arith.negf %56 : f64
    %58 = arith.mulf %57, %43 : f64
    %59 = arith.mulf %23, %25 : f64
    %60 = arith.mulf %27, %27 : f64
    %61 = arith.subf %59, %60 : f64
    %62 = arith.mulf %61, %43 : f64
    affine.store %62, %alloca_25[0, 0] : memref<3x3xf64>
    affine.store %48, %alloca_25[0, 1] : memref<3x3xf64>
    affine.store %54, %alloca_25[0, 2] : memref<3x3xf64>
    affine.store %48, %alloca_25[1, 0] : memref<3x3xf64>
    %63 = affine.load %arg0[0] : memref<?xf64>
    %64 = affine.load %arg0[5] : memref<?xf64>
    %65 = arith.mulf %63, %64 : f64
    %66 = affine.load %arg0[2] : memref<?xf64>
    %67 = arith.mulf %66, %66 : f64
    %68 = arith.subf %65, %67 : f64
    %69 = arith.mulf %68, %43 : f64
    affine.store %69, %alloca_25[1, 1] : memref<3x3xf64>
    affine.store %58, %alloca_25[1, 2] : memref<3x3xf64>
    affine.store %54, %alloca_25[2, 0] : memref<3x3xf64>
    affine.store %58, %alloca_25[2, 1] : memref<3x3xf64>
    %70 = affine.load %arg0[0] : memref<?xf64>
    %71 = affine.load %arg0[3] : memref<?xf64>
    %72 = arith.mulf %70, %71 : f64
    %73 = affine.load %arg0[1] : memref<?xf64>
    %74 = arith.mulf %73, %73 : f64
    %75 = arith.subf %72, %74 : f64
    %76 = arith.mulf %75, %43 : f64
    affine.store %76, %alloca_25[2, 2] : memref<3x3xf64>
    %77 = affine.load %arg0[24] : memref<?xf64>
    %78 = math.powf %77, %cst_6 : f64
    %79 = call @fmax(%cst_4, %78) : (f64, f64) -> f64
    %80 = math.powf %79, %cst_6 : f64
    %81 = arith.mulf %79, %79 : f64
    %82 = affine.load %alloca_27[55, 0] : memref<58x3xf64>
    affine.store %82, %alloca_24[0, 0] : memref<3x3xf64>
    %83 = affine.load %alloca_27[56, 0] : memref<58x3xf64>
    affine.store %83, %alloca_24[0, 1] : memref<3x3xf64>
    %84 = affine.load %alloca_27[57, 0] : memref<58x3xf64>
    affine.store %84, %alloca_24[0, 2] : memref<3x3xf64>
    %85 = affine.load %alloca_27[55, 1] : memref<58x3xf64>
    affine.store %85, %alloca_24[1, 0] : memref<3x3xf64>
    %86 = affine.load %alloca_27[56, 1] : memref<58x3xf64>
    affine.store %86, %alloca_24[1, 1] : memref<3x3xf64>
    %87 = affine.load %alloca_27[57, 1] : memref<58x3xf64>
    affine.store %87, %alloca_24[1, 2] : memref<3x3xf64>
    %88 = affine.load %alloca_27[55, 2] : memref<58x3xf64>
    affine.store %88, %alloca_24[2, 0] : memref<3x3xf64>
    %89 = affine.load %alloca_27[56, 2] : memref<58x3xf64>
    affine.store %89, %alloca_24[2, 1] : memref<3x3xf64>
    %90 = affine.load %alloca_27[57, 2] : memref<58x3xf64>
    affine.store %90, %alloca_24[2, 2] : memref<3x3xf64>
    %91 = affine.load %alloca_27[25, 0] : memref<58x3xf64>
    affine.store %91, %alloca_23[0, 0] : memref<3x3xf64>
    %92 = affine.load %alloca_27[26, 0] : memref<58x3xf64>
    affine.store %92, %alloca_23[0, 1] : memref<3x3xf64>
    %93 = affine.load %alloca_27[27, 0] : memref<58x3xf64>
    affine.store %93, %alloca_23[0, 2] : memref<3x3xf64>
    %94 = affine.load %alloca_27[25, 1] : memref<58x3xf64>
    affine.store %94, %alloca_23[1, 0] : memref<3x3xf64>
    %95 = affine.load %alloca_27[26, 1] : memref<58x3xf64>
    affine.store %95, %alloca_23[1, 1] : memref<3x3xf64>
    %96 = affine.load %alloca_27[27, 1] : memref<58x3xf64>
    affine.store %96, %alloca_23[1, 2] : memref<3x3xf64>
    %97 = affine.load %alloca_27[25, 2] : memref<58x3xf64>
    affine.store %97, %alloca_23[2, 0] : memref<3x3xf64>
    %98 = affine.load %alloca_27[26, 2] : memref<58x3xf64>
    affine.store %98, %alloca_23[2, 1] : memref<3x3xf64>
    %99 = affine.load %alloca_27[27, 2] : memref<58x3xf64>
    affine.store %99, %alloca_23[2, 2] : memref<3x3xf64>
    %100 = affine.load %alloca_27[37, 0] : memref<58x3xf64>
    affine.store %100, %alloca_22[0, 0, 0, 0] : memref<3x3x3x3xf64>
    %101 = affine.load %alloca_27[38, 0] : memref<58x3xf64>
    affine.store %101, %alloca_22[0, 0, 0, 1] : memref<3x3x3x3xf64>
    %102 = affine.load %alloca_27[39, 0] : memref<58x3xf64>
    affine.store %102, %alloca_22[0, 0, 0, 2] : memref<3x3x3x3xf64>
    affine.store %101, %alloca_22[0, 0, 1, 0] : memref<3x3x3x3xf64>
    %103 = affine.load %alloca_27[40, 0] : memref<58x3xf64>
    affine.store %103, %alloca_22[0, 0, 1, 1] : memref<3x3x3x3xf64>
    %104 = affine.load %alloca_27[41, 0] : memref<58x3xf64>
    affine.store %104, %alloca_22[0, 0, 1, 2] : memref<3x3x3x3xf64>
    affine.store %102, %alloca_22[0, 0, 2, 0] : memref<3x3x3x3xf64>
    affine.store %104, %alloca_22[0, 0, 2, 1] : memref<3x3x3x3xf64>
    %105 = affine.load %alloca_27[42, 0] : memref<58x3xf64>
    affine.store %105, %alloca_22[0, 0, 2, 2] : memref<3x3x3x3xf64>
    %106 = affine.load %alloca_27[43, 0] : memref<58x3xf64>
    affine.store %106, %alloca_22[0, 1, 0, 0] : memref<3x3x3x3xf64>
    %107 = affine.load %alloca_27[44, 0] : memref<58x3xf64>
    affine.store %107, %alloca_22[0, 1, 0, 1] : memref<3x3x3x3xf64>
    %108 = affine.load %alloca_27[45, 0] : memref<58x3xf64>
    affine.store %108, %alloca_22[0, 1, 0, 2] : memref<3x3x3x3xf64>
    affine.store %107, %alloca_22[0, 1, 1, 0] : memref<3x3x3x3xf64>
    %109 = affine.load %alloca_27[46, 0] : memref<58x3xf64>
    affine.store %109, %alloca_22[0, 1, 1, 1] : memref<3x3x3x3xf64>
    %110 = affine.load %alloca_27[47, 0] : memref<58x3xf64>
    affine.store %110, %alloca_22[0, 1, 1, 2] : memref<3x3x3x3xf64>
    affine.store %108, %alloca_22[0, 1, 2, 0] : memref<3x3x3x3xf64>
    affine.store %110, %alloca_22[0, 1, 2, 1] : memref<3x3x3x3xf64>
    %111 = affine.load %alloca_27[48, 0] : memref<58x3xf64>
    affine.store %111, %alloca_22[0, 1, 2, 2] : memref<3x3x3x3xf64>
    %112 = affine.load %alloca_27[49, 0] : memref<58x3xf64>
    affine.store %112, %alloca_22[0, 2, 0, 0] : memref<3x3x3x3xf64>
    %113 = affine.load %alloca_27[50, 0] : memref<58x3xf64>
    affine.store %113, %alloca_22[0, 2, 0, 1] : memref<3x3x3x3xf64>
    %114 = affine.load %alloca_27[51, 0] : memref<58x3xf64>
    affine.store %114, %alloca_22[0, 2, 0, 2] : memref<3x3x3x3xf64>
    affine.store %113, %alloca_22[0, 2, 1, 0] : memref<3x3x3x3xf64>
    %115 = affine.load %alloca_27[52, 0] : memref<58x3xf64>
    affine.store %115, %alloca_22[0, 2, 1, 1] : memref<3x3x3x3xf64>
    %116 = affine.load %alloca_27[53, 0] : memref<58x3xf64>
    affine.store %116, %alloca_22[0, 2, 1, 2] : memref<3x3x3x3xf64>
    affine.store %114, %alloca_22[0, 2, 2, 0] : memref<3x3x3x3xf64>
    affine.store %116, %alloca_22[0, 2, 2, 1] : memref<3x3x3x3xf64>
    %117 = affine.load %alloca_27[54, 0] : memref<58x3xf64>
    affine.store %117, %alloca_22[0, 2, 2, 2] : memref<3x3x3x3xf64>
    %118 = affine.load %alloca_27[37, 1] : memref<58x3xf64>
    affine.store %118, %alloca_22[1, 0, 0, 0] : memref<3x3x3x3xf64>
    %119 = affine.load %alloca_27[38, 1] : memref<58x3xf64>
    affine.store %119, %alloca_22[1, 0, 0, 1] : memref<3x3x3x3xf64>
    %120 = affine.load %alloca_27[39, 1] : memref<58x3xf64>
    affine.store %120, %alloca_22[1, 0, 0, 2] : memref<3x3x3x3xf64>
    affine.store %119, %alloca_22[1, 0, 1, 0] : memref<3x3x3x3xf64>
    %121 = affine.load %alloca_27[40, 1] : memref<58x3xf64>
    affine.store %121, %alloca_22[1, 0, 1, 1] : memref<3x3x3x3xf64>
    %122 = affine.load %alloca_27[41, 1] : memref<58x3xf64>
    affine.store %122, %alloca_22[1, 0, 1, 2] : memref<3x3x3x3xf64>
    affine.store %120, %alloca_22[1, 0, 2, 0] : memref<3x3x3x3xf64>
    affine.store %122, %alloca_22[1, 0, 2, 1] : memref<3x3x3x3xf64>
    %123 = affine.load %alloca_27[42, 1] : memref<58x3xf64>
    affine.store %123, %alloca_22[1, 0, 2, 2] : memref<3x3x3x3xf64>
    %124 = affine.load %alloca_27[43, 1] : memref<58x3xf64>
    affine.store %124, %alloca_22[1, 1, 0, 0] : memref<3x3x3x3xf64>
    %125 = affine.load %alloca_27[44, 1] : memref<58x3xf64>
    affine.store %125, %alloca_22[1, 1, 0, 1] : memref<3x3x3x3xf64>
    %126 = affine.load %alloca_27[45, 1] : memref<58x3xf64>
    affine.store %126, %alloca_22[1, 1, 0, 2] : memref<3x3x3x3xf64>
    affine.store %125, %alloca_22[1, 1, 1, 0] : memref<3x3x3x3xf64>
    %127 = affine.load %alloca_27[46, 1] : memref<58x3xf64>
    affine.store %127, %alloca_22[1, 1, 1, 1] : memref<3x3x3x3xf64>
    %128 = affine.load %alloca_27[47, 1] : memref<58x3xf64>
    affine.store %128, %alloca_22[1, 1, 1, 2] : memref<3x3x3x3xf64>
    affine.store %126, %alloca_22[1, 1, 2, 0] : memref<3x3x3x3xf64>
    affine.store %128, %alloca_22[1, 1, 2, 1] : memref<3x3x3x3xf64>
    %129 = affine.load %alloca_27[48, 1] : memref<58x3xf64>
    affine.store %129, %alloca_22[1, 1, 2, 2] : memref<3x3x3x3xf64>
    %130 = affine.load %alloca_27[49, 1] : memref<58x3xf64>
    affine.store %130, %alloca_22[1, 2, 0, 0] : memref<3x3x3x3xf64>
    %131 = affine.load %alloca_27[50, 1] : memref<58x3xf64>
    affine.store %131, %alloca_22[1, 2, 0, 1] : memref<3x3x3x3xf64>
    %132 = affine.load %alloca_27[51, 1] : memref<58x3xf64>
    affine.store %132, %alloca_22[1, 2, 0, 2] : memref<3x3x3x3xf64>
    affine.store %131, %alloca_22[1, 2, 1, 0] : memref<3x3x3x3xf64>
    %133 = affine.load %alloca_27[52, 1] : memref<58x3xf64>
    affine.store %133, %alloca_22[1, 2, 1, 1] : memref<3x3x3x3xf64>
    %134 = affine.load %alloca_27[53, 1] : memref<58x3xf64>
    affine.store %134, %alloca_22[1, 2, 1, 2] : memref<3x3x3x3xf64>
    affine.store %132, %alloca_22[1, 2, 2, 0] : memref<3x3x3x3xf64>
    affine.store %134, %alloca_22[1, 2, 2, 1] : memref<3x3x3x3xf64>
    %135 = affine.load %alloca_27[54, 1] : memref<58x3xf64>
    affine.store %135, %alloca_22[1, 2, 2, 2] : memref<3x3x3x3xf64>
    %136 = affine.load %alloca_27[37, 2] : memref<58x3xf64>
    affine.store %136, %alloca_22[2, 0, 0, 0] : memref<3x3x3x3xf64>
    %137 = affine.load %alloca_27[38, 2] : memref<58x3xf64>
    affine.store %137, %alloca_22[2, 0, 0, 1] : memref<3x3x3x3xf64>
    %138 = affine.load %alloca_27[39, 2] : memref<58x3xf64>
    affine.store %138, %alloca_22[2, 0, 0, 2] : memref<3x3x3x3xf64>
    affine.store %137, %alloca_22[2, 0, 1, 0] : memref<3x3x3x3xf64>
    %139 = affine.load %alloca_27[40, 2] : memref<58x3xf64>
    affine.store %139, %alloca_22[2, 0, 1, 1] : memref<3x3x3x3xf64>
    %140 = affine.load %alloca_27[41, 2] : memref<58x3xf64>
    affine.store %140, %alloca_22[2, 0, 1, 2] : memref<3x3x3x3xf64>
    affine.store %138, %alloca_22[2, 0, 2, 0] : memref<3x3x3x3xf64>
    affine.store %140, %alloca_22[2, 0, 2, 1] : memref<3x3x3x3xf64>
    %141 = affine.load %alloca_27[42, 2] : memref<58x3xf64>
    affine.store %141, %alloca_22[2, 0, 2, 2] : memref<3x3x3x3xf64>
    %142 = affine.load %alloca_27[43, 2] : memref<58x3xf64>
    affine.store %142, %alloca_22[2, 1, 0, 0] : memref<3x3x3x3xf64>
    %143 = affine.load %alloca_27[44, 2] : memref<58x3xf64>
    affine.store %143, %alloca_22[2, 1, 0, 1] : memref<3x3x3x3xf64>
    %144 = affine.load %alloca_27[45, 2] : memref<58x3xf64>
    affine.store %144, %alloca_22[2, 1, 0, 2] : memref<3x3x3x3xf64>
    affine.store %143, %alloca_22[2, 1, 1, 0] : memref<3x3x3x3xf64>
    %145 = affine.load %alloca_27[46, 2] : memref<58x3xf64>
    affine.store %145, %alloca_22[2, 1, 1, 1] : memref<3x3x3x3xf64>
    %146 = affine.load %alloca_27[47, 2] : memref<58x3xf64>
    affine.store %146, %alloca_22[2, 1, 1, 2] : memref<3x3x3x3xf64>
    affine.store %144, %alloca_22[2, 1, 2, 0] : memref<3x3x3x3xf64>
    affine.store %146, %alloca_22[2, 1, 2, 1] : memref<3x3x3x3xf64>
    %147 = affine.load %alloca_27[48, 2] : memref<58x3xf64>
    affine.store %147, %alloca_22[2, 1, 2, 2] : memref<3x3x3x3xf64>
    %148 = affine.load %alloca_27[49, 2] : memref<58x3xf64>
    affine.store %148, %alloca_22[2, 2, 0, 0] : memref<3x3x3x3xf64>
    %149 = affine.load %alloca_27[50, 2] : memref<58x3xf64>
    affine.store %149, %alloca_22[2, 2, 0, 1] : memref<3x3x3x3xf64>
    %150 = affine.load %alloca_27[51, 2] : memref<58x3xf64>
    affine.store %150, %alloca_22[2, 2, 0, 2] : memref<3x3x3x3xf64>
    affine.store %149, %alloca_22[2, 2, 1, 0] : memref<3x3x3x3xf64>
    %151 = affine.load %alloca_27[52, 2] : memref<58x3xf64>
    affine.store %151, %alloca_22[2, 2, 1, 1] : memref<3x3x3x3xf64>
    %152 = affine.load %alloca_27[53, 2] : memref<58x3xf64>
    affine.store %152, %alloca_22[2, 2, 1, 2] : memref<3x3x3x3xf64>
    affine.store %150, %alloca_22[2, 2, 2, 0] : memref<3x3x3x3xf64>
    affine.store %152, %alloca_22[2, 2, 2, 1] : memref<3x3x3x3xf64>
    %153 = affine.load %alloca_27[54, 2] : memref<58x3xf64>
    affine.store %153, %alloca_22[2, 2, 2, 2] : memref<3x3x3x3xf64>
    %154 = affine.load %alloca_27[13, 0] : memref<58x3xf64>
    affine.store %154, %alloca_21[0, 0] : memref<3x3xf64>
    %155 = affine.load %alloca_27[14, 0] : memref<58x3xf64>
    affine.store %155, %alloca_21[0, 1] : memref<3x3xf64>
    %156 = affine.load %alloca_27[15, 0] : memref<58x3xf64>
    affine.store %156, %alloca_21[0, 2] : memref<3x3xf64>
    %157 = affine.load %alloca_27[13, 1] : memref<58x3xf64>
    affine.store %157, %alloca_21[1, 0] : memref<3x3xf64>
    %158 = affine.load %alloca_27[14, 1] : memref<58x3xf64>
    affine.store %158, %alloca_21[1, 1] : memref<3x3xf64>
    %159 = affine.load %alloca_27[15, 1] : memref<58x3xf64>
    affine.store %159, %alloca_21[1, 2] : memref<3x3xf64>
    %160 = affine.load %alloca_27[13, 2] : memref<58x3xf64>
    affine.store %160, %alloca_21[2, 0] : memref<3x3xf64>
    %161 = affine.load %alloca_27[14, 2] : memref<58x3xf64>
    affine.store %161, %alloca_21[2, 1] : memref<3x3xf64>
    %162 = affine.load %alloca_27[15, 2] : memref<58x3xf64>
    affine.store %162, %alloca_21[2, 2] : memref<3x3xf64>
    %163 = arith.divf %cst_6, %80 : f64
    %164 = arith.mulf %62, %82 : f64
    %165 = arith.mulf %69, %86 : f64
    %166 = arith.addf %164, %165 : f64
    %167 = arith.mulf %76, %90 : f64
    %168 = arith.addf %166, %167 : f64
    %169 = arith.addf %83, %85 : f64
    %170 = arith.mulf %48, %169 : f64
    %171 = arith.addf %168, %170 : f64
    %172 = arith.addf %84, %88 : f64
    %173 = arith.mulf %54, %172 : f64
    %174 = arith.addf %171, %173 : f64
    %175 = arith.addf %87, %89 : f64
    %176 = arith.mulf %58, %175 : f64
    %177 = arith.addf %174, %176 : f64
    %178 = arith.mulf %163, %cst_3 : f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = memref.load %alloca_26[%c0, %arg8] : memref<3x3xf64>
      %317 = memref.load %alloca_21[%arg8, %c0] : memref<3x3xf64>
      %318 = memref.load %alloca_26[%c1, %arg8] : memref<3x3xf64>
      %319 = memref.load %alloca_21[%arg8, %c1] : memref<3x3xf64>
      %320 = memref.load %alloca_26[%c2, %arg8] : memref<3x3xf64>
      %321 = memref.load %alloca_21[%arg8, %c2] : memref<3x3xf64>
      scf.for %arg9 = %arg8 to %c3 step %c1 {
        %322 = memref.load %alloca_21[%arg9, %c0] : memref<3x3xf64>
        %323 = arith.mulf %316, %322 : f64
        %324 = memref.load %alloca_26[%c0, %arg9] : memref<3x3xf64>
        %325 = arith.mulf %324, %317 : f64
        %326 = arith.addf %323, %325 : f64
        %327 = memref.load %alloca_21[%arg9, %c1] : memref<3x3xf64>
        %328 = arith.mulf %318, %327 : f64
        %329 = arith.addf %326, %328 : f64
        %330 = memref.load %alloca_26[%c1, %arg9] : memref<3x3xf64>
        %331 = arith.mulf %330, %319 : f64
        %332 = arith.addf %329, %331 : f64
        %333 = memref.load %alloca_21[%arg9, %c2] : memref<3x3xf64>
        %334 = arith.mulf %320, %333 : f64
        %335 = arith.addf %332, %334 : f64
        %336 = memref.load %alloca_26[%c2, %arg9] : memref<3x3xf64>
        %337 = arith.mulf %336, %321 : f64
        %338 = arith.addf %335, %337 : f64
        %339 = memref.load %alloca_22[%c0, %c0, %arg8, %arg9] : memref<3x3x3x3xf64>
        %340 = arith.mulf %62, %339 : f64
        %341 = memref.load %alloca_22[%c1, %c1, %arg8, %arg9] : memref<3x3x3x3xf64>
        %342 = arith.mulf %69, %341 : f64
        %343 = arith.addf %340, %342 : f64
        %344 = memref.load %alloca_22[%c2, %c2, %arg8, %arg9] : memref<3x3x3x3xf64>
        %345 = arith.mulf %76, %344 : f64
        %346 = arith.addf %343, %345 : f64
        %347 = memref.load %alloca_22[%c0, %c1, %arg8, %arg9] : memref<3x3x3x3xf64>
        %348 = memref.load %alloca_22[%c1, %c0, %arg8, %arg9] : memref<3x3x3x3xf64>
        %349 = arith.addf %347, %348 : f64
        %350 = arith.mulf %48, %349 : f64
        %351 = arith.addf %346, %350 : f64
        %352 = memref.load %alloca_22[%c0, %c2, %arg8, %arg9] : memref<3x3x3x3xf64>
        %353 = memref.load %alloca_22[%c2, %c0, %arg8, %arg9] : memref<3x3x3x3xf64>
        %354 = arith.addf %352, %353 : f64
        %355 = arith.mulf %54, %354 : f64
        %356 = arith.addf %351, %355 : f64
        %357 = memref.load %alloca_22[%c1, %c2, %arg8, %arg9] : memref<3x3x3x3xf64>
        %358 = memref.load %alloca_22[%c2, %c1, %arg8, %arg9] : memref<3x3x3x3xf64>
        %359 = arith.addf %357, %358 : f64
        %360 = arith.mulf %58, %359 : f64
        %361 = arith.addf %356, %360 : f64
        %362 = memref.load %alloca_24[%arg8, %arg9] : memref<3x3xf64>
        %363 = memref.load %alloca_24[%arg9, %arg8] : memref<3x3xf64>
        %364 = arith.addf %362, %363 : f64
        %365 = arith.mulf %178, %364 : f64
        %366 = arith.mulf %338, %cst_3 : f64
        %367 = arith.addf %365, %366 : f64
        %368 = arith.subf %367, %361 : f64
        %369 = memref.load %alloca_26[%arg8, %arg9] : memref<3x3xf64>
        %370 = arith.mulf %163, %369 : f64
        %371 = arith.mulf %370, %177 : f64
        %372 = arith.addf %368, %371 : f64
        memref.store %372, %alloca_20[%arg8, %arg9] : memref<3x3xf64>
        memref.store %372, %alloca_20[%arg9, %arg8] : memref<3x3xf64>
      }
    }
    %179 = affine.load %alloca_20[0, 0] : memref<3x3xf64>
    %180 = arith.mulf %62, %179 : f64
    %181 = affine.load %alloca_20[1, 1] : memref<3x3xf64>
    %182 = arith.mulf %69, %181 : f64
    %183 = arith.addf %180, %182 : f64
    %184 = affine.load %alloca_20[2, 2] : memref<3x3xf64>
    %185 = arith.mulf %76, %184 : f64
    %186 = arith.addf %183, %185 : f64
    %187 = affine.load %alloca_20[0, 1] : memref<3x3xf64>
    %188 = arith.mulf %48, %187 : f64
    %189 = affine.load %alloca_20[0, 2] : memref<3x3xf64>
    %190 = arith.mulf %54, %189 : f64
    %191 = arith.addf %188, %190 : f64
    %192 = affine.load %alloca_20[1, 2] : memref<3x3xf64>
    %193 = arith.mulf %58, %192 : f64
    %194 = arith.addf %191, %193 : f64
    %195 = arith.mulf %194, %cst_5 : f64
    %196 = arith.addf %186, %195 : f64
    %197 = arith.mulf %81, %196 : f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      scf.for %arg9 = %arg8 to %c3 step %c1 {
        %316 = memref.load %alloca_23[%arg8, %arg9] : memref<3x3xf64>
        %317 = memref.load %alloca_23[%arg9, %arg8] : memref<3x3xf64>
        %318 = arith.addf %316, %317 : f64
        %319 = arith.mulf %318, %cst_3 : f64
        memref.store %319, %alloca_19[%arg8, %arg9] : memref<3x3xf64>
        memref.store %319, %alloca_19[%arg9, %arg8] : memref<3x3xf64>
      }
    }
    %198 = affine.load %alloca_19[0, 0] : memref<3x3xf64>
    %199 = arith.mulf %62, %198 : f64
    %200 = affine.load %alloca_19[1, 1] : memref<3x3xf64>
    %201 = arith.mulf %69, %200 : f64
    %202 = arith.addf %199, %201 : f64
    %203 = affine.load %alloca_19[2, 2] : memref<3x3xf64>
    %204 = arith.mulf %76, %203 : f64
    %205 = arith.addf %202, %204 : f64
    %206 = affine.load %alloca_19[0, 1] : memref<3x3xf64>
    %207 = arith.mulf %48, %206 : f64
    %208 = affine.load %alloca_19[0, 2] : memref<3x3xf64>
    %209 = arith.mulf %54, %208 : f64
    %210 = arith.addf %207, %209 : f64
    %211 = affine.load %alloca_19[1, 2] : memref<3x3xf64>
    %212 = arith.mulf %58, %211 : f64
    %213 = arith.addf %210, %212 : f64
    %214 = arith.mulf %213, %cst_5 : f64
    %215 = arith.addf %205, %214 : f64
    %216 = arith.mulf %81, %215 : f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      scf.for %arg9 = %arg8 to %c3 step %c1 {
        %316 = memref.load %alloca_19[%arg8, %arg9] : memref<3x3xf64>
        %317 = arith.negf %316 : f64
        %318 = memref.load %alloca_20[%arg8, %arg9] : memref<3x3xf64>
        %319 = arith.mulf %5, %318 : f64
        %320 = arith.addf %317, %319 : f64
        memref.store %320, %alloca_18[%arg8, %arg9] : memref<3x3xf64>
        memref.store %320, %alloca_18[%arg9, %arg8] : memref<3x3xf64>
      }
    }
    %217 = arith.mulf %5, %196 : f64
    %218 = arith.subf %217, %215 : f64
    %219 = arith.mulf %218, %cst_0 : f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      scf.for %arg9 = %arg8 to %c3 step %c1 {
        %316 = memref.load %alloca_26[%arg8, %arg9] : memref<3x3xf64>
        %317 = arith.mulf %219, %316 : f64
        %318 = memref.load %alloca_18[%arg8, %arg9] : memref<3x3xf64>
        %319 = arith.subf %318, %317 : f64
        memref.store %319, %alloca_18[%arg8, %arg9] : memref<3x3xf64>
        memref.store %319, %alloca_18[%arg9, %arg8] : memref<3x3xf64>
      }
    }
    %220 = affine.load %arg0[17] : memref<?xf64>
    %221 = affine.load %arg0[18] : memref<?xf64>
    %222 = affine.load %arg0[19] : memref<?xf64>
    %223 = affine.load %alloca_27[6, 0] : memref<58x3xf64>
    affine.store %223, %alloca_17[0, 0, 0] : memref<3x3x3xf64>
    %224 = affine.load %alloca_27[7, 0] : memref<58x3xf64>
    affine.store %224, %alloca_17[0, 0, 1] : memref<3x3x3xf64>
    %225 = affine.load %alloca_27[8, 0] : memref<58x3xf64>
    affine.store %225, %alloca_17[0, 0, 2] : memref<3x3x3xf64>
    affine.store %224, %alloca_17[0, 1, 0] : memref<3x3x3xf64>
    %226 = affine.load %alloca_27[9, 0] : memref<58x3xf64>
    affine.store %226, %alloca_17[0, 1, 1] : memref<3x3x3xf64>
    %227 = affine.load %alloca_27[10, 0] : memref<58x3xf64>
    affine.store %227, %alloca_17[0, 1, 2] : memref<3x3x3xf64>
    affine.store %225, %alloca_17[0, 2, 0] : memref<3x3x3xf64>
    affine.store %227, %alloca_17[0, 2, 1] : memref<3x3x3xf64>
    %228 = affine.load %alloca_27[11, 0] : memref<58x3xf64>
    affine.store %228, %alloca_17[0, 2, 2] : memref<3x3x3xf64>
    %229 = affine.load %alloca_27[6, 1] : memref<58x3xf64>
    affine.store %229, %alloca_17[1, 0, 0] : memref<3x3x3xf64>
    %230 = affine.load %alloca_27[7, 1] : memref<58x3xf64>
    affine.store %230, %alloca_17[1, 0, 1] : memref<3x3x3xf64>
    %231 = affine.load %alloca_27[8, 1] : memref<58x3xf64>
    affine.store %231, %alloca_17[1, 0, 2] : memref<3x3x3xf64>
    affine.store %230, %alloca_17[1, 1, 0] : memref<3x3x3xf64>
    %232 = affine.load %alloca_27[9, 1] : memref<58x3xf64>
    affine.store %232, %alloca_17[1, 1, 1] : memref<3x3x3xf64>
    %233 = affine.load %alloca_27[10, 1] : memref<58x3xf64>
    affine.store %233, %alloca_17[1, 1, 2] : memref<3x3x3xf64>
    affine.store %231, %alloca_17[1, 2, 0] : memref<3x3x3xf64>
    affine.store %233, %alloca_17[1, 2, 1] : memref<3x3x3xf64>
    %234 = affine.load %alloca_27[11, 1] : memref<58x3xf64>
    affine.store %234, %alloca_17[1, 2, 2] : memref<3x3x3xf64>
    %235 = affine.load %alloca_27[6, 2] : memref<58x3xf64>
    affine.store %235, %alloca_17[2, 0, 0] : memref<3x3x3xf64>
    %236 = affine.load %alloca_27[7, 2] : memref<58x3xf64>
    affine.store %236, %alloca_17[2, 0, 1] : memref<3x3x3xf64>
    %237 = affine.load %alloca_27[8, 2] : memref<58x3xf64>
    affine.store %237, %alloca_17[2, 0, 2] : memref<3x3x3xf64>
    affine.store %236, %alloca_17[2, 1, 0] : memref<3x3x3xf64>
    %238 = affine.load %alloca_27[9, 2] : memref<58x3xf64>
    affine.store %238, %alloca_17[2, 1, 1] : memref<3x3x3xf64>
    %239 = affine.load %alloca_27[10, 2] : memref<58x3xf64>
    affine.store %239, %alloca_17[2, 1, 2] : memref<3x3x3xf64>
    affine.store %237, %alloca_17[2, 2, 0] : memref<3x3x3xf64>
    affine.store %239, %alloca_17[2, 2, 1] : memref<3x3x3xf64>
    %240 = affine.load %alloca_27[11, 2] : memref<58x3xf64>
    affine.store %240, %alloca_17[2, 2, 2] : memref<3x3x3xf64>
    %241 = affine.load %alloca_27[23, 0] : memref<58x3xf64>
    affine.store %241, %alloca_16[0] : memref<3xf64>
    %242 = affine.load %alloca_27[23, 1] : memref<58x3xf64>
    affine.store %242, %alloca_16[1] : memref<3xf64>
    %243 = affine.load %alloca_27[23, 2] : memref<58x3xf64>
    affine.store %243, %alloca_16[2] : memref<3xf64>
    %244 = arith.negf %216 : f64
    %245 = arith.mulf %5, %197 : f64
    %246 = arith.addf %244, %245 : f64
    %247 = affine.load %alloca_27[12, 0] : memref<58x3xf64>
    affine.store %247, %alloca_15[0] : memref<3xf64>
    %248 = affine.load %alloca_27[12, 1] : memref<58x3xf64>
    affine.store %248, %alloca_15[1] : memref<3xf64>
    %249 = affine.load %alloca_27[12, 2] : memref<58x3xf64>
    affine.store %249, %alloca_15[2] : memref<3xf64>
    %250 = arith.mulf %5, %cst_3 : f64
    %251 = memref.get_global @CCZ4e : memref<1xf64>
    %252 = affine.load %251[0] : memref<1xf64>
    %253 = arith.mulf %250, %252 : f64
    %254 = arith.mulf %253, %252 : f64
    %255 = arith.mulf %254, %197 : f64
    %256 = affine.load %alloca_27[28, 0] : memref<58x3xf64>
    affine.store %256, %alloca_14[0, 0, 0] : memref<3x3x3xf64>
    %257 = affine.load %alloca_27[29, 0] : memref<58x3xf64>
    affine.store %257, %alloca_14[0, 0, 1] : memref<3x3x3xf64>
    %258 = affine.load %alloca_27[30, 0] : memref<58x3xf64>
    affine.store %258, %alloca_14[0, 0, 2] : memref<3x3x3xf64>
    %259 = affine.load %alloca_27[31, 0] : memref<58x3xf64>
    affine.store %259, %alloca_14[0, 1, 0] : memref<3x3x3xf64>
    %260 = affine.load %alloca_27[32, 0] : memref<58x3xf64>
    affine.store %260, %alloca_14[0, 1, 1] : memref<3x3x3xf64>
    %261 = affine.load %alloca_27[33, 0] : memref<58x3xf64>
    affine.store %261, %alloca_14[0, 1, 2] : memref<3x3x3xf64>
    %262 = affine.load %alloca_27[34, 0] : memref<58x3xf64>
    affine.store %262, %alloca_14[0, 2, 0] : memref<3x3x3xf64>
    %263 = affine.load %alloca_27[35, 0] : memref<58x3xf64>
    affine.store %263, %alloca_14[0, 2, 1] : memref<3x3x3xf64>
    %264 = affine.load %alloca_27[36, 0] : memref<58x3xf64>
    affine.store %264, %alloca_14[0, 2, 2] : memref<3x3x3xf64>
    %265 = affine.load %alloca_27[28, 1] : memref<58x3xf64>
    affine.store %265, %alloca_14[1, 0, 0] : memref<3x3x3xf64>
    %266 = affine.load %alloca_27[29, 1] : memref<58x3xf64>
    affine.store %266, %alloca_14[1, 0, 1] : memref<3x3x3xf64>
    %267 = affine.load %alloca_27[30, 1] : memref<58x3xf64>
    affine.store %267, %alloca_14[1, 0, 2] : memref<3x3x3xf64>
    %268 = affine.load %alloca_27[31, 1] : memref<58x3xf64>
    affine.store %268, %alloca_14[1, 1, 0] : memref<3x3x3xf64>
    %269 = affine.load %alloca_27[32, 1] : memref<58x3xf64>
    affine.store %269, %alloca_14[1, 1, 1] : memref<3x3x3xf64>
    %270 = affine.load %alloca_27[33, 1] : memref<58x3xf64>
    affine.store %270, %alloca_14[1, 1, 2] : memref<3x3x3xf64>
    %271 = affine.load %alloca_27[34, 1] : memref<58x3xf64>
    affine.store %271, %alloca_14[1, 2, 0] : memref<3x3x3xf64>
    %272 = affine.load %alloca_27[35, 1] : memref<58x3xf64>
    affine.store %272, %alloca_14[1, 2, 1] : memref<3x3x3xf64>
    %273 = affine.load %alloca_27[36, 1] : memref<58x3xf64>
    affine.store %273, %alloca_14[1, 2, 2] : memref<3x3x3xf64>
    %274 = affine.load %alloca_27[28, 2] : memref<58x3xf64>
    affine.store %274, %alloca_14[2, 0, 0] : memref<3x3x3xf64>
    %275 = affine.load %alloca_27[29, 2] : memref<58x3xf64>
    affine.store %275, %alloca_14[2, 0, 1] : memref<3x3x3xf64>
    %276 = affine.load %alloca_27[30, 2] : memref<58x3xf64>
    affine.store %276, %alloca_14[2, 0, 2] : memref<3x3x3xf64>
    %277 = affine.load %alloca_27[31, 2] : memref<58x3xf64>
    affine.store %277, %alloca_14[2, 1, 0] : memref<3x3x3xf64>
    %278 = affine.load %alloca_27[32, 2] : memref<58x3xf64>
    affine.store %278, %alloca_14[2, 1, 1] : memref<3x3x3xf64>
    %279 = affine.load %alloca_27[33, 2] : memref<58x3xf64>
    affine.store %279, %alloca_14[2, 1, 2] : memref<3x3x3xf64>
    %280 = affine.load %alloca_27[34, 2] : memref<58x3xf64>
    affine.store %280, %alloca_14[2, 2, 0] : memref<3x3x3xf64>
    %281 = affine.load %alloca_27[35, 2] : memref<58x3xf64>
    affine.store %281, %alloca_14[2, 2, 1] : memref<3x3x3xf64>
    %282 = affine.load %alloca_27[36, 2] : memref<58x3xf64>
    affine.store %282, %alloca_14[2, 2, 2] : memref<3x3x3xf64>
    affine.store %cst_7, %alloca_13[0] : memref<3xf64>
    affine.store %cst_7, %alloca_13[1] : memref<3xf64>
    affine.store %cst_7, %alloca_13[2] : memref<3xf64>
    %283 = memref.get_global @CCZ4s : memref<1xi32>
    %284 = memref.get_global @CCZ4s : memref<1xi32>
    %285 = memref.load %284[%c0] : memref<1xi32>
    %286 = arith.sitofp %285 : i32 to f64
    %287 = arith.divf %286, %cst_1 : f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = memref.load %283[%c0] : memref<1xi32>
      %317 = arith.muli %3, %316 : i32
      %318 = arith.sitofp %317 : i32 to f64
      %319:3 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %cst_7, %arg11 = %cst_7, %arg12 = %cst_7) -> (f64, f64, f64) {
        %325 = memref.load %alloca_25[%arg8, %arg9] : memref<3x3xf64>
        %326 = memref.load %alloca_15[%arg9] : memref<3xf64>
        %327 = memref.load %alloca_16[%arg9] : memref<3xf64>
        %328 = arith.mulf %327, %cst_2 : f64
        %329 = arith.subf %326, %328 : f64
        %330 = arith.mulf %5, %329 : f64
        %331 = memref.load %alloca_17[%arg9, %c0, %c0] : memref<3x3x3xf64>
        %332 = arith.mulf %62, %331 : f64
        %333 = memref.load %alloca_17[%arg9, %c1, %c1] : memref<3x3x3xf64>
        %334 = arith.mulf %69, %333 : f64
        %335 = arith.addf %332, %334 : f64
        %336 = memref.load %alloca_17[%arg9, %c2, %c2] : memref<3x3x3xf64>
        %337 = arith.mulf %76, %336 : f64
        %338 = arith.addf %335, %337 : f64
        %339 = memref.load %alloca_17[%arg9, %c0, %c1] : memref<3x3x3xf64>
        %340 = arith.mulf %48, %339 : f64
        %341 = memref.load %alloca_17[%arg9, %c0, %c2] : memref<3x3x3xf64>
        %342 = arith.mulf %54, %341 : f64
        %343 = arith.addf %340, %342 : f64
        %344 = memref.load %alloca_17[%arg9, %c1, %c2] : memref<3x3x3xf64>
        %345 = arith.mulf %58, %344 : f64
        %346 = arith.addf %343, %345 : f64
        %347 = arith.mulf %346, %cst_5 : f64
        %348 = arith.addf %338, %347 : f64
        %349 = arith.mulf %5, %348 : f64
        %350 = arith.mulf %318, %349 : f64
        %351 = arith.addf %330, %350 : f64
        %352 = arith.mulf %325, %351 : f64
        %353 = arith.addf %arg12, %352 : f64
        %354:2 = scf.for %arg13 = %c0 to %c3 step %c1 iter_args(%arg14 = %arg10, %arg15 = %arg11) -> (f64, f64) {
          %355 = memref.load %alloca_25[%arg9, %arg13] : memref<3x3xf64>
          %356 = memref.load %alloca_14[%arg9, %arg13, %arg8] : memref<3x3x3xf64>
          %357 = arith.mulf %355, %356 : f64
          %358 = arith.addf %arg15, %357 : f64
          %359 = memref.load %alloca_14[%arg9, %arg13, %arg13] : memref<3x3x3xf64>
          %360 = memref.load %alloca_14[%arg13, %arg9, %arg13] : memref<3x3x3xf64>
          %361 = arith.addf %359, %360 : f64
          %362 = arith.mulf %325, %361 : f64
          %363 = arith.addf %arg14, %362 : f64
          scf.yield %363, %358 : f64, f64
        }
        scf.yield %354#0, %354#1, %353 : f64, f64, f64
      }
      %320 = arith.mulf %319#2, %cst_5 : f64
      %321 = arith.mulf %286, %319#1 : f64
      %322 = arith.addf %320, %321 : f64
      %323 = arith.mulf %287, %319#0 : f64
      %324 = arith.addf %322, %323 : f64
      memref.store %324, %alloca_13[%arg8] : memref<3xf64>
    }
    %288 = memref.get_global @CCZ4b : memref<1xi32>
    %289 = memref.get_global @CCZ4s : memref<1xi32>
    %290 = memref.load %288[%c0] : memref<1xi32>
    %291 = arith.cmpi eq, %290, %c0_i32 : i32
    %292 = memref.load %289[%c0] : memref<1xi32>
    %293 = arith.sitofp %292 : i32 to f64
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = memref.load %alloca_13[%arg8] : memref<3xf64>
      memref.store %316, %alloca_12[%arg8] : memref<3xf64>
      %317 = scf.if %291 -> (f64) {
        %319 = memref.load %alloca_21[%c0, %arg8] : memref<3x3xf64>
        %320 = arith.mulf %220, %319 : f64
        %321 = memref.load %alloca_21[%c1, %arg8] : memref<3x3xf64>
        %322 = arith.mulf %221, %321 : f64
        %323 = arith.addf %320, %322 : f64
        %324 = memref.load %alloca_21[%c2, %arg8] : memref<3x3xf64>
        %325 = arith.mulf %222, %324 : f64
        %326 = arith.addf %323, %325 : f64
        %327 = arith.addf %316, %326 : f64
        memref.store %327, %alloca_12[%arg8] : memref<3xf64>
        scf.yield %327 : f64
      } else {
        scf.yield %316 : f64
      }
      %318 = arith.mulf %317, %293 : f64
      memref.store %318, %alloca_12[%arg8] : memref<3xf64>
    }
    affine.store %cst_7, %arg7[0] : memref<?xf64>
    affine.store %cst_7, %arg7[1] : memref<?xf64>
    affine.store %cst_7, %arg7[2] : memref<?xf64>
    affine.store %cst_7, %arg7[3] : memref<?xf64>
    affine.store %cst_7, %arg7[4] : memref<?xf64>
    affine.store %cst_7, %arg7[5] : memref<?xf64>
    %294 = affine.load %alloca_18[0, 0] : memref<3x3xf64>
    %295 = arith.mulf %81, %294 : f64
    %296 = arith.negf %295 : f64
    affine.store %296, %arg7[6] : memref<?xf64>
    %297 = affine.load %alloca_18[0, 1] : memref<3x3xf64>
    %298 = arith.mulf %81, %297 : f64
    %299 = arith.negf %298 : f64
    affine.store %299, %arg7[7] : memref<?xf64>
    %300 = affine.load %alloca_18[0, 2] : memref<3x3xf64>
    %301 = arith.mulf %81, %300 : f64
    %302 = arith.negf %301 : f64
    affine.store %302, %arg7[8] : memref<?xf64>
    %303 = affine.load %alloca_18[1, 1] : memref<3x3xf64>
    %304 = arith.mulf %81, %303 : f64
    %305 = arith.negf %304 : f64
    affine.store %305, %arg7[9] : memref<?xf64>
    %306 = affine.load %alloca_18[1, 2] : memref<3x3xf64>
    %307 = arith.mulf %81, %306 : f64
    %308 = arith.negf %307 : f64
    affine.store %308, %arg7[10] : memref<?xf64>
    %309 = affine.load %alloca_18[2, 2] : memref<3x3xf64>
    %310 = arith.mulf %81, %309 : f64
    %311 = arith.negf %310 : f64
    affine.store %311, %arg7[11] : memref<?xf64>
    %312 = arith.negf %255 : f64
    affine.store %312, %arg7[12] : memref<?xf64>
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = arith.index_cast %arg8 : index to i32
      %317 = arith.addi %316, %c13_i32 : i32
      %318 = arith.index_cast %317 : i32 to index
      %319 = memref.load %alloca_13[%arg8] : memref<3xf64>
      %320 = arith.negf %319 : f64
      memref.store %320, %arg7[%318] : memref<?xf64>
    }
    affine.store %cst_7, %arg7[16] : memref<?xf64>
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = arith.index_cast %arg8 : index to i32
      %317 = arith.addi %316, %c17_i32 : i32
      %318 = arith.index_cast %317 : i32 to index
      memref.store %cst_7, %arg7[%318] : memref<?xf64>
    }
    scf.for %arg8 = %c0 to %c3 step %c1 {
      %316 = arith.index_cast %arg8 : index to i32
      %317 = arith.addi %316, %c20_i32 : i32
      %318 = arith.index_cast %317 : i32 to index
      %319 = memref.load %alloca_12[%arg8] : memref<3xf64>
      %320 = arith.negf %319 : f64
      memref.store %320, %arg7[%318] : memref<?xf64>
    }
    %313 = arith.negf %246 : f64
    affine.store %313, %arg7[23] : memref<?xf64>
    affine.store %cst_7, %arg7[24] : memref<?xf64>
    %314 = affine.load %0[0] : memref<1xi8>
    %315 = arith.cmpi eq, %314, %c0_i8 : i8
    scf.if %315 {
      affine.store %cst_7, %alloca_11[0] : memref<3xf64>
      affine.store %cst_7, %alloca_11[1] : memref<3xf64>
      affine.store %cst_7, %alloca_11[2] : memref<3xf64>
      %316 = arith.negf %5 : f64
      %317 = arith.mulf %316, %5 : f64
      %318 = arith.mulf %317, %10 : f64
      %319 = memref.get_global @CCZ4c : memref<1xf64>
      %320 = memref.get_global @CCZ4s : memref<1xi32>
      %321 = memref.load %319[%c0] : memref<1xf64>
      %322 = arith.mulf %321, %cst_5 : f64
      %323 = memref.load %320[%c0] : memref<1xi32>
      %324 = arith.sitofp %323 : i32 to f64
      %325 = arith.mulf %324, %5 : f64
      %326 = arith.mulf %325, %10 : f64
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = memref.load %alloca_16[%arg8] : memref<3xf64>
        %420 = memref.load %alloca_15[%arg8] : memref<3xf64>
        %421 = arith.mulf %322, %420 : f64
        %422 = arith.subf %419, %421 : f64
        %423 = arith.mulf %318, %422 : f64
        %424 = memref.load %alloca_17[%arg8, %c0, %c0] : memref<3x3x3xf64>
        %425 = arith.mulf %62, %424 : f64
        %426 = memref.load %alloca_17[%arg8, %c1, %c1] : memref<3x3x3xf64>
        %427 = arith.mulf %69, %426 : f64
        %428 = arith.addf %425, %427 : f64
        %429 = memref.load %alloca_17[%arg8, %c2, %c2] : memref<3x3x3xf64>
        %430 = arith.mulf %76, %429 : f64
        %431 = arith.addf %428, %430 : f64
        %432 = memref.load %alloca_17[%arg8, %c0, %c1] : memref<3x3x3xf64>
        %433 = arith.mulf %48, %432 : f64
        %434 = memref.load %alloca_17[%arg8, %c0, %c2] : memref<3x3x3xf64>
        %435 = arith.mulf %54, %434 : f64
        %436 = arith.addf %433, %435 : f64
        %437 = memref.load %alloca_17[%arg8, %c1, %c2] : memref<3x3x3xf64>
        %438 = arith.mulf %58, %437 : f64
        %439 = arith.addf %436, %438 : f64
        %440 = arith.mulf %439, %cst_5 : f64
        %441 = arith.addf %431, %440 : f64
        %442 = arith.mulf %5, %441 : f64
        %443 = arith.mulf %326, %442 : f64
        %444 = arith.subf %423, %443 : f64
        memref.store %444, %alloca_11[%arg8] : memref<3xf64>
      }
      %327 = memref.get_global @CCZ4f : memref<1xf64>
      %328 = affine.load %327[0] : memref<1xf64>
      %329 = affine.load %alloca_27[20, 0] : memref<58x3xf64>
      %330 = arith.mulf %328, %329 : f64
      affine.store %330, %alloca_10[0, 0] : memref<3x3xf64>
      %331 = affine.load %327[0] : memref<1xf64>
      %332 = affine.load %alloca_27[21, 0] : memref<58x3xf64>
      %333 = arith.mulf %331, %332 : f64
      affine.store %333, %alloca_10[0, 1] : memref<3x3xf64>
      %334 = affine.load %327[0] : memref<1xf64>
      %335 = affine.load %alloca_27[22, 0] : memref<58x3xf64>
      %336 = arith.mulf %334, %335 : f64
      affine.store %336, %alloca_10[0, 2] : memref<3x3xf64>
      %337 = affine.load %327[0] : memref<1xf64>
      %338 = affine.load %alloca_27[20, 1] : memref<58x3xf64>
      %339 = arith.mulf %337, %338 : f64
      affine.store %339, %alloca_10[1, 0] : memref<3x3xf64>
      %340 = affine.load %327[0] : memref<1xf64>
      %341 = affine.load %alloca_27[21, 1] : memref<58x3xf64>
      %342 = arith.mulf %340, %341 : f64
      affine.store %342, %alloca_10[1, 1] : memref<3x3xf64>
      %343 = affine.load %327[0] : memref<1xf64>
      %344 = affine.load %alloca_27[22, 1] : memref<58x3xf64>
      %345 = arith.mulf %343, %344 : f64
      affine.store %345, %alloca_10[1, 2] : memref<3x3xf64>
      %346 = affine.load %327[0] : memref<1xf64>
      %347 = affine.load %alloca_27[20, 2] : memref<58x3xf64>
      %348 = arith.mulf %346, %347 : f64
      affine.store %348, %alloca_10[2, 0] : memref<3x3xf64>
      %349 = affine.load %327[0] : memref<1xf64>
      %350 = affine.load %alloca_27[21, 2] : memref<58x3xf64>
      %351 = arith.mulf %349, %350 : f64
      affine.store %351, %alloca_10[2, 1] : memref<3x3xf64>
      %352 = affine.load %327[0] : memref<1xf64>
      %353 = affine.load %alloca_27[22, 2] : memref<58x3xf64>
      %354 = arith.mulf %352, %353 : f64
      affine.store %354, %alloca_10[2, 2] : memref<3x3xf64>
      %355 = memref.get_global @CCZ4mu : memref<1xf64>
      %356 = memref.get_global @CCZ4s : memref<1xi32>
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = affine.load %355[0] : memref<1xf64>
        %420 = arith.mulf %419, %6 : f64
        %421 = affine.load %356[0] : memref<1xi32>
        %422 = arith.sitofp %421 : i32 to f64
        scf.for %arg9 = %c0 to %c3 step %c1 {
          %423:2 = scf.for %arg10 = %c0 to %c3 step %c1 iter_args(%arg11 = %cst_7, %arg12 = %cst_7) -> (f64, f64) {
            %430 = memref.load %alloca_25[%arg9, %arg10] : memref<3x3xf64>
            %431 = memref.load %alloca_24[%arg8, %arg10] : memref<3x3xf64>
            %432 = memref.load %alloca_24[%arg10, %arg8] : memref<3x3xf64>
            %433 = arith.subf %431, %432 : f64
            %434 = arith.mulf %430, %433 : f64
            %435 = arith.addf %arg12, %434 : f64
            %436 = scf.for %arg13 = %c0 to %c3 step %c1 iter_args(%arg14 = %arg11) -> (f64) {
              %437 = scf.for %arg15 = %c0 to %c3 step %c1 iter_args(%arg16 = %arg14) -> (f64) {
                %438 = memref.load %alloca_25[%arg13, %arg15] : memref<3x3xf64>
                %439 = arith.mulf %430, %438 : f64
                %440 = memref.load %alloca_22[%arg8, %arg15, %arg10, %arg13] : memref<3x3x3x3xf64>
                %441 = memref.load %alloca_22[%arg15, %arg8, %arg10, %arg13] : memref<3x3x3x3xf64>
                %442 = arith.subf %440, %441 : f64
                %443 = arith.mulf %439, %442 : f64
                %444 = arith.addf %arg16, %443 : f64
                scf.yield %444 : f64
              }
              scf.yield %437 : f64
            }
            scf.yield %436, %435 : f64, f64
          }
          %424 = arith.mulf %163, %423#1 : f64
          %425 = arith.subf %424, %423#0 : f64
          %426 = arith.mulf %420, %425 : f64
          %427 = memref.load %alloca_10[%arg8, %arg9] : memref<3x3xf64>
          %428 = arith.addf %427, %426 : f64
          memref.store %428, %alloca_10[%arg8, %arg9] : memref<3x3xf64>
          %429 = arith.mulf %428, %422 : f64
          memref.store %429, %alloca_10[%arg8, %arg9] : memref<3x3xf64>
        }
      }
      %357 = arith.negf %5 : f64
      %358 = memref.get_global @CCZ4s : memref<1xi32>
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = memref.load %alloca_17[%arg8, %c0, %c0] : memref<3x3x3xf64>
        %420 = arith.mulf %62, %419 : f64
        %421 = memref.load %alloca_17[%arg8, %c1, %c1] : memref<3x3x3xf64>
        %422 = arith.mulf %69, %421 : f64
        %423 = arith.addf %420, %422 : f64
        %424 = memref.load %alloca_17[%arg8, %c2, %c2] : memref<3x3x3xf64>
        %425 = arith.mulf %76, %424 : f64
        %426 = arith.addf %423, %425 : f64
        %427 = memref.load %alloca_17[%arg8, %c0, %c1] : memref<3x3x3xf64>
        %428 = arith.mulf %48, %427 : f64
        %429 = memref.load %alloca_17[%arg8, %c0, %c2] : memref<3x3x3xf64>
        %430 = arith.mulf %54, %429 : f64
        %431 = arith.addf %428, %430 : f64
        %432 = memref.load %alloca_17[%arg8, %c1, %c2] : memref<3x3x3xf64>
        %433 = arith.mulf %58, %432 : f64
        %434 = arith.addf %431, %433 : f64
        %435 = arith.mulf %434, %cst_5 : f64
        %436 = arith.addf %426, %435 : f64
        %437 = arith.mulf %5, %436 : f64
        scf.for %arg9 = %c0 to %c3 step %c1 {
          %438 = arith.cmpi slt, %arg9, %c3 : index
          scf.if %438 {
            %439 = affine.load %358[0] : memref<1xi32>
            %440 = arith.sitofp %439 : i32 to f64
            %441 = arith.divf %440, %cst_1 : f64
            %442 = arith.divf %440, %cst : f64
            scf.for %arg10 = %arg9 to %c3 step %c1 {
              %443 = memref.load %alloca_26[%arg9, %arg10] : memref<3x3xf64>
              %444:2 = scf.for %arg11 = %c0 to %c3 step %c1 iter_args(%arg12 = %cst_7, %arg13 = %cst_7) -> (f64, f64) {
                %455 = memref.load %alloca_14[%arg8, %arg11, %arg11] : memref<3x3x3xf64>
                %456 = memref.load %alloca_14[%arg11, %arg8, %arg11] : memref<3x3x3xf64>
                %457 = arith.addf %455, %456 : f64
                %458 = arith.mulf %443, %457 : f64
                %459 = arith.addf %arg13, %458 : f64
                %460 = memref.load %alloca_26[%arg11, %arg9] : memref<3x3xf64>
                %461 = memref.load %alloca_14[%arg8, %arg10, %arg11] : memref<3x3x3xf64>
                %462 = memref.load %alloca_14[%arg10, %arg8, %arg11] : memref<3x3x3xf64>
                %463 = arith.addf %461, %462 : f64
                %464 = arith.mulf %460, %463 : f64
                %465 = memref.load %alloca_26[%arg11, %arg10] : memref<3x3xf64>
                %466 = memref.load %alloca_14[%arg8, %arg9, %arg11] : memref<3x3x3xf64>
                %467 = memref.load %alloca_14[%arg9, %arg8, %arg11] : memref<3x3x3xf64>
                %468 = arith.addf %466, %467 : f64
                %469 = arith.mulf %465, %468 : f64
                %470 = arith.addf %464, %469 : f64
                %471 = arith.addf %arg12, %470 : f64
                scf.yield %471, %459 : f64, f64
              }
              %445 = memref.load %alloca_17[%arg8, %arg9, %arg10] : memref<3x3x3xf64>
              %446 = arith.mulf %357, %445 : f64
              %447 = memref.load %alloca_26[%arg9, %arg10] : memref<3x3xf64>
              %448 = arith.mulf %447, %cst_0 : f64
              %449 = arith.mulf %448, %437 : f64
              %450 = arith.addf %446, %449 : f64
              %451 = arith.mulf %441, %444#1 : f64
              %452 = arith.subf %450, %451 : f64
              %453 = arith.mulf %442, %444#0 : f64
              %454 = arith.addf %452, %453 : f64
              memref.store %454, %alloca_9[%arg8, %arg9, %arg10] : memref<3x3x3xf64>
            }
          }
        }
      }
      %359 = arith.divf %cst_0, %163 : f64
      %360 = memref.get_global @CCZ4s : memref<1xi32>
      %361 = memref.load %360[%c0] : memref<1xi32>
      %362 = arith.sitofp %361 : i32 to f64
      %363 = arith.divf %362, %cst_1 : f64
      %364 = arith.divf %363, %163 : f64
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %cst_7) -> (f64) {
          %446 = memref.load %alloca_14[%arg8, %arg9, %arg9] : memref<3x3x3xf64>
          %447 = memref.load %alloca_14[%arg9, %arg8, %arg9] : memref<3x3x3xf64>
          %448 = arith.addf %446, %447 : f64
          %449 = arith.addf %arg10, %448 : f64
          scf.yield %449 : f64
        }
        %420 = memref.load %alloca_16[%arg8] : memref<3xf64>
        %421 = arith.mulf %5, %420 : f64
        %422 = memref.load %alloca_17[%arg8, %c0, %c0] : memref<3x3x3xf64>
        %423 = arith.mulf %62, %422 : f64
        %424 = memref.load %alloca_17[%arg8, %c1, %c1] : memref<3x3x3xf64>
        %425 = arith.mulf %69, %424 : f64
        %426 = arith.addf %423, %425 : f64
        %427 = memref.load %alloca_17[%arg8, %c2, %c2] : memref<3x3x3xf64>
        %428 = arith.mulf %76, %427 : f64
        %429 = arith.addf %426, %428 : f64
        %430 = memref.load %alloca_17[%arg8, %c0, %c1] : memref<3x3x3xf64>
        %431 = arith.mulf %48, %430 : f64
        %432 = memref.load %alloca_17[%arg8, %c0, %c2] : memref<3x3x3xf64>
        %433 = arith.mulf %54, %432 : f64
        %434 = arith.addf %431, %433 : f64
        %435 = memref.load %alloca_17[%arg8, %c1, %c2] : memref<3x3x3xf64>
        %436 = arith.mulf %58, %435 : f64
        %437 = arith.addf %434, %436 : f64
        %438 = arith.mulf %437, %cst_5 : f64
        %439 = arith.addf %429, %438 : f64
        %440 = arith.mulf %5, %439 : f64
        %441 = arith.mulf %362, %440 : f64
        %442 = arith.addf %421, %441 : f64
        %443 = arith.mulf %359, %442 : f64
        %444 = arith.mulf %364, %419 : f64
        %445 = arith.subf %443, %444 : f64
        memref.store %445, %alloca[%arg8] : memref<3xf64>
      }
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = memref.load %alloca_11[%arg8] : memref<3xf64>
        %420 = arith.negf %419 : f64
        %421 = arith.addi %arg8, %c25 : index
        memref.store %420, %arg7[%421] : memref<?xf64>
      }
      %365 = affine.load %alloca_10[0, 0] : memref<3x3xf64>
      %366 = arith.negf %365 : f64
      affine.store %366, %arg7[28] : memref<?xf64>
      %367 = affine.load %alloca_10[0, 1] : memref<3x3xf64>
      %368 = arith.negf %367 : f64
      affine.store %368, %arg7[29] : memref<?xf64>
      %369 = affine.load %alloca_10[0, 2] : memref<3x3xf64>
      %370 = arith.negf %369 : f64
      affine.store %370, %arg7[30] : memref<?xf64>
      %371 = affine.load %alloca_10[1, 0] : memref<3x3xf64>
      %372 = arith.negf %371 : f64
      affine.store %372, %arg7[31] : memref<?xf64>
      %373 = affine.load %alloca_10[1, 1] : memref<3x3xf64>
      %374 = arith.negf %373 : f64
      affine.store %374, %arg7[32] : memref<?xf64>
      %375 = affine.load %alloca_10[1, 2] : memref<3x3xf64>
      %376 = arith.negf %375 : f64
      affine.store %376, %arg7[33] : memref<?xf64>
      %377 = affine.load %alloca_10[2, 0] : memref<3x3xf64>
      %378 = arith.negf %377 : f64
      affine.store %378, %arg7[34] : memref<?xf64>
      %379 = affine.load %alloca_10[2, 1] : memref<3x3xf64>
      %380 = arith.negf %379 : f64
      affine.store %380, %arg7[35] : memref<?xf64>
      %381 = affine.load %alloca_10[2, 2] : memref<3x3xf64>
      %382 = arith.negf %381 : f64
      affine.store %382, %arg7[36] : memref<?xf64>
      %383 = affine.load %alloca_9[0, 0, 0] : memref<3x3x3xf64>
      %384 = arith.negf %383 : f64
      affine.store %384, %arg7[37] : memref<?xf64>
      %385 = affine.load %alloca_9[0, 0, 1] : memref<3x3x3xf64>
      %386 = arith.negf %385 : f64
      affine.store %386, %arg7[38] : memref<?xf64>
      %387 = affine.load %alloca_9[0, 0, 2] : memref<3x3x3xf64>
      %388 = arith.negf %387 : f64
      affine.store %388, %arg7[39] : memref<?xf64>
      %389 = affine.load %alloca_9[0, 1, 1] : memref<3x3x3xf64>
      %390 = arith.negf %389 : f64
      affine.store %390, %arg7[40] : memref<?xf64>
      %391 = affine.load %alloca_9[0, 1, 2] : memref<3x3x3xf64>
      %392 = arith.negf %391 : f64
      affine.store %392, %arg7[41] : memref<?xf64>
      %393 = affine.load %alloca_9[0, 2, 2] : memref<3x3x3xf64>
      %394 = arith.negf %393 : f64
      affine.store %394, %arg7[42] : memref<?xf64>
      %395 = affine.load %alloca_9[1, 0, 0] : memref<3x3x3xf64>
      %396 = arith.negf %395 : f64
      affine.store %396, %arg7[43] : memref<?xf64>
      %397 = affine.load %alloca_9[1, 0, 1] : memref<3x3x3xf64>
      %398 = arith.negf %397 : f64
      affine.store %398, %arg7[44] : memref<?xf64>
      %399 = affine.load %alloca_9[1, 0, 2] : memref<3x3x3xf64>
      %400 = arith.negf %399 : f64
      affine.store %400, %arg7[45] : memref<?xf64>
      %401 = affine.load %alloca_9[1, 1, 1] : memref<3x3x3xf64>
      %402 = arith.negf %401 : f64
      affine.store %402, %arg7[46] : memref<?xf64>
      %403 = affine.load %alloca_9[1, 1, 2] : memref<3x3x3xf64>
      %404 = arith.negf %403 : f64
      affine.store %404, %arg7[47] : memref<?xf64>
      %405 = affine.load %alloca_9[1, 2, 2] : memref<3x3x3xf64>
      %406 = arith.negf %405 : f64
      affine.store %406, %arg7[48] : memref<?xf64>
      %407 = affine.load %alloca_9[2, 0, 0] : memref<3x3x3xf64>
      %408 = arith.negf %407 : f64
      affine.store %408, %arg7[49] : memref<?xf64>
      %409 = affine.load %alloca_9[2, 0, 1] : memref<3x3x3xf64>
      %410 = arith.negf %409 : f64
      affine.store %410, %arg7[50] : memref<?xf64>
      %411 = affine.load %alloca_9[2, 0, 2] : memref<3x3x3xf64>
      %412 = arith.negf %411 : f64
      affine.store %412, %arg7[51] : memref<?xf64>
      %413 = affine.load %alloca_9[2, 1, 1] : memref<3x3x3xf64>
      %414 = arith.negf %413 : f64
      affine.store %414, %arg7[52] : memref<?xf64>
      %415 = affine.load %alloca_9[2, 1, 2] : memref<3x3x3xf64>
      %416 = arith.negf %415 : f64
      affine.store %416, %arg7[53] : memref<?xf64>
      %417 = affine.load %alloca_9[2, 2, 2] : memref<3x3x3xf64>
      %418 = arith.negf %417 : f64
      affine.store %418, %arg7[54] : memref<?xf64>
      scf.for %arg8 = %c0 to %c3 step %c1 {
        %419 = arith.index_cast %arg8 : index to i32
        %420 = arith.addi %419, %c30_i32 : i32
        %421 = arith.index_cast %420 : i32 to index
        %422 = memref.load %alloca[%arg8] : memref<3xf64>
        %423 = arith.negf %422 : f64
        %424 = arith.addi %421, %c25 : index
        memref.store %423, %arg7[%424] : memref<?xf64>
      }
    }
    return
  }
}
