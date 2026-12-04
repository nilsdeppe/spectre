// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Evolution/Systems/ScalarWave/MassPotential.hpp"

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/EagerMath/DotProduct.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"

namespace ScalarWave {
void mass_potential(const gsl::not_null<Scalar<DataVector>*> result,
                    const Scalar<DataVector>& psi, const double& scalarmass) {
  get(*result) = 0.5 * scalarmass * scalarmass * get(psi) * get(psi);
}

Scalar<DataVector> mass_potential(const Scalar<DataVector>& psi,
                                  const double& scalarmass) {
  Scalar<DataVector> result{get(psi).size()};
  mass_potential(make_not_null(&result), psi, scalarmass);
  return result;
}
}  // namespace ScalarWave

#define INSTANTIATE(_, data)                                   \
  template void ScalarWave::mass_potential(                    \
      const gsl::not_null<Scalar<DataVector>*> result,         \
      const Scalar<DataVector>& psi, const double scalarmass); \
  template Scalar<DataVector> ScalarWave::mass_potential(      \
      const Scalar<DataVector>& psi, const double& scalarmass);

#undef INSTANTIATE
