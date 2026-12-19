// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <cstddef>
#include <initializer_list>
#include <memory>
#include <type_traits>

#include "DataStructures/DataBox/MetavariablesTag.hpp"
#include "DataStructures/DataBox/TagTraits.hpp"
#include "Utilities/NoSuchType.hpp"
#include "Utilities/TMPL.hpp"
#include "Utilities/TypeTraits/IsA.hpp"

namespace Tags {
/*!
 * \ingroup DataBoxTagsGroup
 * \brief Tag used to retrieve the DataBox from the `db::get` function
 *
 * The main use of this tag is to allow fetching the DataBox from itself. The
 * primary use case is to allow an invokable to take a DataBox as an argument
 * when called through `db::apply`.
 *
 * \snippet Test_DataBox.cpp databox_self_tag_example
 */
struct DataBox {
  // Trick to get friend function declaration to compile but a const
  // NoSuchtype****& is rather useless
  using type = NoSuchType****;
};
}  // namespace Tags

namespace db {

namespace detail {
template <typename TagsList,
          typename MatchingTagsList = tmpl::filter<
              TagsList, tt::is_a<Parallel::Tags::MetavariablesImpl, tmpl::_1>>>
struct metavars_tag_impl {
  static_assert(tmpl::size<MatchingTagsList>::value == 1);
  using type = tmpl::front<MatchingTagsList>;
};

template <typename TagsList>
struct metavars_tag_impl<TagsList, tmpl::list<>> {
  using type = NoSuchType;
};

// Number of tags in `TagList` that are `Tag` or derive from it, and the index
// of the first one. This is equivalent to filtering `TagList` with
// `std::is_base_of`, but uses the compiler builtin in a fold expression so no
// class templates are instantiated per tag in the list. Looking up tags is
// done for every tag retrieved from or mutated in every DataBox, so with
// hundreds of tags per DataBox the brigand-based filter is a significant
// fraction of the compile time of executables.
template <typename Tag, typename TagList>
struct matching_tags_info;

template <typename Tag, typename... Tags>
struct matching_tags_info<Tag, tmpl::list<Tags...>> {
  static constexpr size_t count =
      (size_t{0} + ... + static_cast<size_t>(__is_base_of(Tag, Tags)));
  static constexpr size_t first_index =
      tmpl2::index_of_first_true({__is_base_of(Tag, Tags)...});
};

template <typename Tag>
constexpr bool is_special_tag_v =
    std::is_same_v<Tag, ::Tags::DataBox> or
    std::is_same_v<Tag, Parallel::Tags::Metavariables>;

template <typename Tag, typename TagList, bool IsSpecial, size_t Count>
struct first_matching_tag_impl {
  using type =
      tmpl::at_c<TagList, matching_tags_info<Tag, TagList>::first_index>;
};

template <typename Tag, typename TagList, size_t Count>
struct first_matching_tag_impl<Tag, TagList, true, Count> {
  using type = Tag;
};

template <typename Tag, typename TagList>
struct first_matching_tag_impl<Tag, TagList, false, 0> {
  static_assert(std::is_same<Tag, NoSuchType>::value,
                "Could not find the DataBox tag in the list of DataBox tags. "
                "The first template parameter of 'first_matching_tag_impl' is "
                "the tag that cannot be found and the second is the list of "
                "tags being searched.");
  using type = NoSuchType;
};

template <typename TagList, typename Tag>
constexpr size_t number_of_matching_tags =
    is_special_tag_v<Tag> ? 1 : matching_tags_info<Tag, TagList>::count;

template <typename TagList, typename Tag>
using first_matching_tag = typename first_matching_tag_impl<
    Tag, TagList, is_special_tag_v<Tag>,
    number_of_matching_tags<TagList, Tag>>::type;

template <typename TagList, typename Tag>
struct has_unique_matching_tag
    : std::integral_constant<bool, number_of_matching_tags<TagList, Tag> == 1> {
};

template <typename TagList, typename Tag>
using has_unique_matching_tag_t =
    typename has_unique_matching_tag<TagList, Tag>::type;

template <typename TagList, typename Tag>
constexpr bool has_unique_matching_tag_v =
    has_unique_matching_tag<TagList, Tag>::value;

template <typename TagList, typename Tag>
struct has_no_matching_tag
    : std::integral_constant<bool, number_of_matching_tags<TagList, Tag> == 0> {
};

template <typename TagList, typename Tag>
using has_no_matching_tag_t = typename has_no_matching_tag<TagList, Tag>::type;

template <typename TagList, typename Tag>
constexpr bool has_no_matching_tag_v = has_no_matching_tag<TagList, Tag>::value;

template <typename T>
struct ConvertToConst {
  using type = const T&;
};

template <typename T>
struct ConvertToConst<std::unique_ptr<T>> {
  using type = const T&;
};

template <typename Tag, typename TagsList>
struct const_item_type_impl {
  using type = typename db::detail::ConvertToConst<
      std::decay_t<typename Tag::type>>::type;
};

template <typename TagsList>
struct const_item_type_impl<Parallel::Tags::Metavariables, TagsList> {
  using type = const typename detail::metavars_tag_impl<TagsList>::type::type&;
};
}  // namespace detail

template <typename Tag, typename TagsList>
using const_item_type =
    typename detail::const_item_type_impl<Tag, TagsList>::type;
}  // namespace db
