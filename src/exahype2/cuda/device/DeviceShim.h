// This file is part of the ExaHyPE2 project. For conditions of distribution and
// use, please see the copyright notice at www.peano-framework.org
#pragma once


/**
 * @file
 *
 * What the PDE terms of a solver may use in device code for Nvidia GPUs
 *
 * exahype2.api.dslhype2.cuda compiles the C++ snippets of the PDE terms for
 * the device with clang, which has neither the C++ standard library nor
 * Peano's headers there. This file declares the subset which the snippets
 * and the generated function bridges need. The compiler has to be given
 * the macro Dimensions.
 */
#include "cstdint"


#define GPUCallableMethod


namespace std {
  inline double sqrt(double x) { return __builtin_sqrt(x); }
  inline double fabs(double x) { return __builtin_fabs(x); }
  inline double abs(double x) { return __builtin_fabs(x); }
  inline int    abs(int x) { return x < 0 ? -x : x; }
  inline double max(double a, double b) { return a < b ? b : a; }
  inline double min(double a, double b) { return b < a ? b : a; }
  inline int    max(int a, int b) { return a < b ? b : a; }
  inline int    min(int a, int b) { return b < a ? b : a; }
} // namespace std


namespace tarch {
  namespace la {
    template <int Size, typename Scalar = double> struct Vector {
      Scalar data[Size];

      Vector() = default;

      Vector(const Scalar* values) {
        for (int i = 0; i < Size; i++) {
          data[i] = values[i];
        }
      }

      Scalar&       operator()(int i) { return data[i]; }
      const Scalar& operator()(int i) const { return data[i]; }
      Scalar&       operator[](int i) { return data[i]; }
      const Scalar& operator[](int i) const { return data[i]; }
    };


    template <typename Result, int Size, typename Scalar>
    inline Vector<Size, Result> convertScalar(const Vector<Size, Scalar>& vector) {
      Vector<Size, Result> result;
      for (int i = 0; i < Size; i++) {
        result(i) = static_cast<Result>(vector(i));
      }
      return result;
    }
  } // namespace la
} // namespace tarch


namespace exahype2 {
  struct Solver {
    enum class Offloadable { Yes };
  };


  namespace fv {
    inline tarch::la::Vector<Dimensions, double> getVolumeSize(
      const tarch::la::Vector<Dimensions, double>& h,
      int                                          numberOfVolumesPerAxisInPatch
    ) {
      tarch::la::Vector<Dimensions, double> result;
      for (int d = 0; d < Dimensions; d++) {
        result(d) = h(d) / static_cast<double>(numberOfVolumesPerAxisInPatch);
      }
      return result;
    }


    inline tarch::la::Vector<Dimensions, double> getVolumeCentre(
      const tarch::la::Vector<Dimensions, double>& x,
      const tarch::la::Vector<Dimensions, double>& h,
      int                                          numberOfVolumesPerAxisInPatch,
      const tarch::la::Vector<Dimensions, int>&    index
    ) {
      const tarch::la::Vector<Dimensions, double> volumeSize = getVolumeSize(h, numberOfVolumesPerAxisInPatch);
      tarch::la::Vector<Dimensions, double>       result;
      for (int d = 0; d < Dimensions; d++) {
        // Same order of operations as on the host, such that both round alike
        result(d) = x(d) - 0.5 * h(d) + 0.5 * volumeSize(d);
        result(d) += index(d) * volumeSize(d);
      }
      return result;
    }


    inline tarch::la::Vector<Dimensions, double> getCentreOfFaceWithinPatch(
      const tarch::la::Vector<Dimensions, double>& x,
      const tarch::la::Vector<Dimensions, double>& h,
      int                                          numberOfVolumesPerAxisInPatch,
      int                                          normal,
      const tarch::la::Vector<Dimensions, int>&    rightVolumeIndex
    ) {
      tarch::la::Vector<Dimensions, double>
        result = getVolumeCentre(x, h, numberOfVolumesPerAxisInPatch, rightVolumeIndex);
      result(normal) -= 0.5 * getVolumeSize(h, numberOfVolumesPerAxisInPatch)(normal);
      return result;
    }
  } // namespace fv
} // namespace exahype2
