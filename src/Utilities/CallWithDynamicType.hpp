// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <optional>
#include <type_traits>
#include <typeinfo>
#include <utility>

#include "TypeTraits/FastPointerCast.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/PrettyType.hpp"
#include "Utilities/Requires.hpp"
#include "Utilities/TMPL.hpp"

namespace CallWithDynamicType_detail {
template <typename Classes>
struct Dispatch;

// All derived classes are tried in a single fold expression rather than by
// recursing over the list. The callable is often a lambda, and the name of
// every function instantiated on a lambda type contains the full signature of
// the function enclosing the lambda, so recursion (one instantiation per
// class) bloats the debug info of large executables considerably.
template <template <typename...> typename List, typename... Classes>
struct Dispatch<List<Classes...>> {
  template <typename Result, typename Base, typename Callable, typename... Args>
  static Result call(Base* const obj, Callable&& f, Args&&... args) {
    const std::type_info& dynamic_type = typeid(*obj);
    if constexpr (std::is_void_v<Result>) {
      if ((... or (dynamic_type == typeid(Classes) and
                   (static_cast<void>(std::forward<Callable>(f)(
                        tt::fast_pointer_cast<pointer<Base, Classes>>(obj),
                        std::forward<Args>(args)...)),
                    true)))) {
        return;
      }
    } else {
      // Pointers are stored for reference results.
      using Storage =
          tmpl::conditional_t<std::is_reference_v<Result>,
                              std::remove_reference_t<Result>*, Result>;
      std::optional<Storage> result{};
      if ((... or (dynamic_type == typeid(Classes) and
                   (result.emplace(store<Result>(std::forward<Callable>(f)(
                        tt::fast_pointer_cast<pointer<Base, Classes>>(obj),
                        std::forward<Args>(args)...))),
                    true)))) {
        if constexpr (std::is_reference_v<Result>) {
          return static_cast<Result>(**result);
        } else {
          return std::move(*result);
        }
      }
    }
    ERROR("Class " << pretty_type::get_runtime_type_name(*obj)
                   << " is not registered with "
                   << pretty_type::get_name<std::remove_const_t<Base>>());
  }

 private:
  template <typename Base, typename Derived>
  using pointer =
      tmpl::conditional_t<std::is_const_v<Base>, const Derived*, Derived*>;

  template <typename Result, typename T>
  static decltype(auto) store(T&& value) {
    if constexpr (std::is_reference_v<Result>) {
      return &value;
    } else {
      return std::forward<T>(value);
    }
  }
};
}  // namespace CallWithDynamicType_detail

/// \ingroup UtilitiesGroup
/// \brief Call a functor with the derived type of a base class pointer.
///
/// \details Calls functor with obj cast to type `T*` where T is the
/// dynamic type of `*obj`.  The decay type of `T` must be in the
/// provided list of classes.
///
/// Extra arguments can be passed by `const&` to the functor.
///
/// \tparam Result the return type
/// \tparam Classes the typelist of derived classes
template <typename Result, typename Classes, typename Base, typename Callable,
          typename... Args>
Result call_with_dynamic_type(Base* const obj, Callable&& f, Args&&... args) {
  return CallWithDynamicType_detail::Dispatch<Classes>::template call<Result>(
      obj, std::forward<Callable>(f), std::forward<Args>(args)...);
}
