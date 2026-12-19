// Distributed under the MIT License.
// See LICENSE.txt for details.

/// \file
/// Defines macro ERROR.

#pragma once

#include <iomanip>
#include <string>

#include "Utilities/ErrorHandling/AbortWithErrorMessage.hpp"
#include "Utilities/ErrorHandling/Breakpoint.hpp"
#include "Utilities/ErrorHandling/DeviceMessage.hpp"
#include "Utilities/ErrorHandling/Exceptions.hpp"
#include "Utilities/ErrorHandling/FloatingPointExceptions.hpp"
#include "Utilities/ForceInline.hpp"
#include "Utilities/Kokkos/KokkosMacros.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/MakeString.hpp"
#include "Utilities/System/Abort.hpp"

/*!
 * \ingroup ErrorHandlingGroup
 * \brief prints an error message to the standard error stream and aborts the
 * program.
 *
 * ERROR should not be used for coding errors, but instead for user errors
 * or failure modes of numerical algorithms. An acceptable use for error is also
 * in the default case of a switch statement.
 *
 * \details
 * The implementation is specialized so that in compile time contexts, a short
 * error message will be thrown, but in runtime contexts, a more verbose error
 * will be printed. This specialization of throwing a short error at compile
 * time greatly reduces the compile time and memory consumption during debug
 * builds of deep and heavily inlined `TensorExpression` tree traversals.
 *
 * To accomplish this, `__builtin_is_constant_evaluated()` is used directly
 * instead of calling a wrapper function because calling a wrapper was found to
 * slightly increase the compile time and memory usage of large
 * `TensorExpression`s when compiling in debug mode.
 *
 * ERROR can also be used in functions that run on a GPU (`KOKKOS_FUNCTION`s).
 * On the GPU the message is streamed into a `DeviceMessage`, which supports
 * fewer types than `std::ostream`, and the program aborts with `Kokkos::abort`.
 *
 * \param m an arbitrary output stream.
 */
// isocpp.org recommends using an `if (true)` instead of a `do
// while(false)` for macros because the latter can mess with inlining
// in some (old?) compilers:
// https://isocpp.org/wiki/faq/misc-technical-issues#macros-with-multi-stmts
// https://isocpp.org/wiki/faq/misc-technical-issues#macros-with-if
// However, Intel's reachability analyzer (as of version 16.0.3
// 20160415) can't figure out that the else branch and everything
// after it is unreachable, causing warnings (and possibly suboptimal
// code generation).
#define SPECTRE_ERROR_ON_HOST(EXCEPTION_TYPE, m)                         \
  do {                                                                   \
    if (__builtin_is_constant_evaluated()) {                             \
      throw std::runtime_error("Failed");                                \
    } else {                                                             \
      /* The ScopedFpeState temporary disables FPEs while the message */ \
      /* is built and lives until the end of the full expression. The */ \
      /* message is deliberately not passed as a lambda to a function */ \
      /* template: names of templates instantiated on a lambda type   */ \
      /* contain the full signature of the enclosing function, which  */ \
      /* bloats debug info by gigabytes in large executables.         */ \
      abort_with_error_message<EXCEPTION_TYPE>(                          \
          __FILE__, __LINE__, static_cast<const char*>(__func__),        \
          (static_cast<void>(ScopedFpeState{false}),                     \
           std::string(MakeString{} << std::setprecision(18)             \
                                    << std::scientific << m)));          \
    }                                                                    \
  } while (false)

#ifdef SPECTRE_KOKKOS
// Kokkos compiles only one of the branches for the host and the GPU,
// respectively.
#define ERROR(m)                                                           \
  do {                                                                     \
    KOKKOS_IF_ON_HOST((SPECTRE_ERROR_ON_HOST(SpectreError, m);))           \
    KOKKOS_IF_ON_DEVICE((SPECTRE_ABORT_ON_DEVICE("DEVICE ERROR", "", m);)) \
  } while (false)
#else
#define ERROR(m) SPECTRE_ERROR_ON_HOST(SpectreError, m)
#endif

/*!
 * \ingroup ErrorHandlingGroup
 * \brief Same as ERROR but will throw `EXCEPTION_TYPE` instead of
 * `SpectreError`.
 *
 * \note Any exception types used must have an associated explicit
 * instantiation in `Utilities/ErrorHandling/AbortWithErrorMessage.cpp`
 */
#ifdef SPECTRE_KOKKOS
#define ERROR_AS(m, EXCEPTION_TYPE)                                        \
  do {                                                                     \
    KOKKOS_IF_ON_HOST((SPECTRE_ERROR_ON_HOST(EXCEPTION_TYPE, m);))         \
    KOKKOS_IF_ON_DEVICE((SPECTRE_ABORT_ON_DEVICE("DEVICE ERROR", "", m);)) \
  } while (false)
#else
#define ERROR_AS(m, EXCEPTION_TYPE) SPECTRE_ERROR_ON_HOST(EXCEPTION_TYPE, m)
#endif

/*!
 * \ingroup ErrorHandlingGroup
 * \brief Same as ERROR but does not print a backtrace. Intended to be used for
 * user errors, such as incorrect values in an input file.
 */
#define SPECTRE_ERROR_NO_TRACE_ON_HOST(m)                                 \
  do {                                                                    \
    if (__builtin_is_constant_evaluated()) {                              \
      throw std::runtime_error("Failed");                                 \
    } else {                                                              \
      const ScopedFpeState disable_fpes_ERROR(false);                     \
      abort_with_error_message_no_trace(                                  \
          __FILE__, __LINE__, static_cast<const char*>(__func__),         \
          MakeString{} << std::setprecision(18) << std::scientific << m); \
    }                                                                     \
  } while (false)

#ifdef SPECTRE_KOKKOS
#define ERROR_NO_TRACE(m)                                                  \
  do {                                                                     \
    KOKKOS_IF_ON_HOST((SPECTRE_ERROR_NO_TRACE_ON_HOST(m);))                \
    KOKKOS_IF_ON_DEVICE((SPECTRE_ABORT_ON_DEVICE("DEVICE ERROR", "", m);)) \
  } while (false)
#else
#define ERROR_NO_TRACE(m) SPECTRE_ERROR_NO_TRACE_ON_HOST(m)
#endif
