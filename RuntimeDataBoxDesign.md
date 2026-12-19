[//]: # (Distributed under the MIT License.)
[//]: # (See LICENSE.txt for details.)

# Runtime DataBox: design and migration plan

Status: draft for discussion. Branch `databox-speedup`.

## 1. Motivation

`db::DataBox<tmpl::list<Tags...>>` is a class template over every tag of a
parallel component (hundreds, once `Variables` subitems and `FromGlobalCache`
tags are expanded). Consequences:

- **Compile time and memory.** The box derives from one `detail::Item<Tag>`
  per tag, and its member templates are instantiated per (tag, box) pair.
  Main translation units (TUs) take minutes and tens of GB of RAM with GCC -g.
- **Debug info.** Every function taking the box carries the full tag list in
  its name (~156 kB per copy for SolveXcts), repeated in nested lambdas.
- **Everything touching the box is a template.** ~500 functions in `src/`
  take `db::DataBox<DbTagsList>&`; Events, AMR criteria etc. use
  `call_with_dynamic_type` instead of virtual functions.

**Goal:** one non-template box type whose contents are determined at runtime,
keeping the tag-based API (`db::get<Tag>`, `db::mutate<Tags>`,
`db::mutate_apply`) and its type safety at call sites.

**Non-goals:** changing compute-tag semantics (lazy evaluation stays), thread
safety, checkpoints that survive rebuilds, and making Events virtual (enabled
by this plan, see Section 6).

## 2. Current state

- One box type per component for all phases; the tag set is fixed at compile
  time and initialization only assigns into existing slots.
- Lookup uses `__is_base_of`: `get<X>` finds `XCompute : X`,
  `FromGlobalCache<X>` etc. (`using base =` in 336 tags).
- `pup` writes simple items positionally in type-list order, without names
  or version. Changing simple tags misreads checkpoints silently.
- `db::Access` (38 uses, DG/subcell) already looks items up through virtual
  functions keyed by tag-name strings.
- Compile-time inspection of the box: ~30 `tag_is_retrievable_v` branches,
  `Requires<list_contains_v<DbTagsList, ...>>` overloads, AMR's
  `mutable_item_creation_tags` + `db::copy_items`, ~40
  `db::get<Parallel::Tags::Metavariables>`.
- Call sites (src / tests): `db::get` ~1000 / ~1900, `db::mutate` ~250 / ~350,
  `db::mutate_apply` ~90 / ~370, `db::create` 4 / ~500.

## 3. Design

### 3.1 Tag keys

A key must identify a tag by its *type*, identically in every TU, shared
library and process, however the type is spelled. Tested with GCC 15.2 and
clang 21.1 (code in `build_keytest/`):

| Key | constexpr | shared libs¹ | spelling-independent |
|---|---|---|---|
| Address `&tag_key<Tag>` | yes | **no** | yes |
| `__PRETTY_FUNCTION__` hash | yes | yes | clang only |
| **A.** same + GCC `-fno-pretty-templates` | **yes** | yes | **yes** |
| **C.** `typeid(KeyOf<Tag>).name()` hash | no | yes | yes |

¹ Same key in libraries loaded with `RTLD_LOCAL` (as CPython does) or built
with `-fvisibility=hidden`. Address keys fail there, e.g. with two Python
modules under clang.

GCC's default `__PRETTY_FUNCTION__` keeps template arguments as written, so
`Foo<3>` and `Foo<3, Frame::Inertial>` hash differently.
`-fno-pretty-templates` prints all arguments; then all 12 spelling test cases
(default arguments, aliases, `size_t`, nesting) agree on both compilers.

**Recommended: compile-time keys (A).**

```cpp
namespace db {
using TagKey = uint64_t;
namespace detail {
template <typename T>
consteval std::string_view raw_name() { return __PRETTY_FUNCTION__; }
template <typename T, typename U = int>
struct Probe {};
#if defined(__GNUC__) and not defined(__clang__)
static_assert(raw_name<Probe<char>>().find("Probe<char, int>") !=
                  std::string_view::npos,
              "DataBox tag keys require -fno-pretty-templates (GCC)");
#endif
}  // namespace detail
template <typename Tag>
inline constexpr TagKey tag_key = detail::fnv1a(detail::raw_name<Tag>());
}  // namespace db
```

- The flag is added for GCC in `cmake/SetupCxxFlags.cmake`; the
  `static_assert` rejects any TU compiled without it. Keys are values, so
  linkage and visibility don't matter.
- Cost: hashing all 343 SolveXcts tags adds nothing on clang and +1.5 s /
  +150 MB on GCC (the SolveXcts main TU takes ~330 s). The flag itself costs
  nothing measurable, but **GCC diagnostics get longer**: function templates
  print all arguments inline instead of `[with T = ...]`.
- Relies on unspecified compiler output. Safeguards: (1) the `Probe` check;
  (2) a unit test comparing keys of many spellings across TUs (P1); (3) in
  Debug builds, `get`/`mutate` also pass `typeid(KeyOf<Tag>)`, so collisions
  and keys differing between TUs are reported with the tag name.
- Collisions within one layout are a compile-time error (64-bit; none among
  SolveXcts' tags). Keys differ between GCC and clang builds (see 3.4).
- Anonymous-namespace tags with equal names in different TUs share a key;
  harmless while a box is only used in the TU defining its tags (tests).

**Alternative (C): runtime mangled-name keys.** `tag_key<Tag>()` returns a
function-local static hash of `typeid(KeyOf<Tag>).name()`. Itanium ABI
mangling is canonical, needs no flag and agrees between GCC and clang. But
keys aren't `constexpr` (a guard check per lookup), and duplicate keys become
a startup error. Only `tag_key` changes, so this can be revisited after P1.

### 3.2 Layout: one immutable table per tag list

Each tag gets one static `ItemOps` table of function pointers (construct,
move, destroy, pup, evaluate for compute items, get_reference for reference
items, update_subitem, print, size_of). These are instantiated per tag, not
per (tag, box), so their names contain only the tag.

```cpp
namespace db {
enum class ItemKind : uint8_t { Simple, SimpleSubitem, Compute, Reference };
struct ItemInfo {
  TagKey key;
  const std::type_info* type;    // Debug cross-checks (3.1)
  std::string name;              // for error messages
  ItemKind kind;
  size_t offset;                 // into the box's storage buffer
  const ItemOps* ops;
  std::vector<size_t> to_reset;  // compute slots to reset on mutation
  std::vector<size_t> subitems;
  std::optional<size_t> parent;
};
class DataBoxLayout {
 public:
  std::optional<size_t> find(TagKey key) const;  // incl. base-tag aliases
  const std::vector<ItemInfo>& items() const;
  uint64_t hash() const;                // all keys and kinds
  uint64_t serialization_hash() const;  // serialized items only (3.4)
};
template <typename TagsList>  // function-local static, registered by hash
const DataBoxLayout& layout();
}  // namespace db
```

Building a layout (once per component, at startup):

1. Expand subitems; collect ops, kind, size, alignment, `argument_tags` keys
   and the `Tag::base` chain in one pack expansion.
2. **Sort slots by key** and compute aligned offsets, so order is the same in
   every process and binary from the same compiler.
3. Map every key, including `base` chains, to its slot. A base reachable from
   two slots is ambiguous (error on lookup, like today's static_assert).
4. Validate, naming tags in errors: duplicate keys, missing or ambiguous
   compute/reference arguments, cycles, `base::type` mismatching the item.
5. Precompute `to_reset` as the transitive closure of dependents (including
   subitem ↔ parent), so a reset is a loop of bit clears.
6. Compute both hashes and register the layout under `hash()`.

The lookup starts as a flat hash map, read-only after construction so
nodegroups need no lock. Faster options are open (Section 7).

### 3.3 The box

```cpp
namespace db {
class DataBox {  // `DataBoxImpl` while the shim (4.1) exists
 public:
  DataBox() = default;  // no layout; only for unpacking
  explicit DataBox(const DataBoxLayout& layout);
  bool contains(TagKey key) const;
  void pup(PUP::er& p);
 private:
  // Out-of-line: lookup, errors, lock check, lazy evaluation.
  const void* get_pointer(TagKey key) const;
  void* mutable_pointer(TagKey key);  // errors unless Simple
  void after_mutate(size_t slot);     // update subitems, reset dependents
  const DataBoxLayout* layout_ = nullptr;
  std::unique_ptr<std::byte[]> storage_;  // one aligned allocation
  mutable DynamicBitset evaluated_;
  bool mutate_locked_ = false;
};
}  // namespace db
```

- `db::get<Tag>(box)` is a `static_cast` of `get_pointer(tag_key<Tag>)`.
  `get`, `mutate`, `mutate_apply`, `apply`, `copy_items` are instantiated per
  (tags, invokable) instead of per (tags, invokable, box). Retrieving by base
  tag is type-correct because the layout checks `base::type`.
- One heap buffer: moving a box moves a pointer, subitems stay valid, and
  `reset_all_subitems()` on move goes away.
- Compute items stay lazy, with today's (lack of) thread safety.
- `::Tags::DataBox` returns the box. `Parallel::Tags::Metavariables` can't be
  typed without the box type; uses switch to the action's `Metavariables`
  template parameter (P3).

### 3.4 Serialization

`pup` writes a compiler-family byte, the layout and serialization hashes,
then each simple non-subitem item in slot order. Subitems are rebuilt and
compute items start unevaluated.

- The **serialization hash** covers (tag key, stored-type key) of the written
  items only. Unpacking into a box with a layout (every `DistributedObject`)
  checks only this hash. So adding/removing compute or reference tags and
  reordering tag lists restart fine, while adding, removing or retyping a
  simple tag is an `ERROR` instead of today's silent misread.
- A box without a layout (Charm++ messages, e.g. AMR snapshots) finds its
  layout through the **layout hash** in the registry.
- A changed `pup` of an item's type is not detected; the documented guarantee
  stays "same binary", but this is strictly safer than today.
- **Restarting with a different compiler family is unsupported** (keys
  differ). `Main::pup` records compiler family and version and errors clearly
  on mismatch (P4). Supporting it later only needs serialization order from
  mangled-name hashes (C), computed once per layout.

### 3.5 Checking

Today's `static_assert`s become:

1. **Startup**: `Main` builds and validates all component layouts.
2. **Compile time, once per component**: one pack expansion checking that
   actions' `argument_tags`/`return_tags` are in the box and that
   `return_tags` are simple.
3. **Runtime**: `get`/`mutate` of a missing tag, or mutating a compute tag, is
   an `ERROR` naming the tag and listing the box's tags. This is the main
   loss: an undeclared `db::get` of a missing tag only fails when executed.

### 3.6 `db::Access` and `ObservationBox`

- `db::Access` becomes an alias of the runtime box; its string maps and
  virtual functions are deleted.
- `ObservationBox` becomes a small runtime box of the observation compute
  tags plus a pointer to the parent box, looked up first.
  `make_observation_box<ComputeTagsList>(box)` keeps its interface but returns
  one non-template type, so Events no longer depend on the box type.

## 4. Migration strategy

### 4.1 Typed shim

During migration `db::DataBox<tmpl::list<Tags...>>` remains, as a thin class
deriving from the runtime box (temporarily `db::DataBoxImpl`) whose default
constructor uses `layout<tmpl::list<Tags...>>()`.

- Existing code compiles unchanged: `DbTagsList` is still deduced and
  `tag_is_retrievable_v` still works. Shim overloads of `db::get` etc. add
  `DEBUG_STATIC_ASSERT`s and forward, keeping today's compile-time errors.
- The `Item<Tags>...` bases and per-box member templates vanish with the
  shim, so part of the compile-time win arrives early; the debug-name win
  follows as signatures drop `DbTagsList`.
- Code migrates PR by PR to `db::DataBoxImpl&`. Once nothing names the shim,
  it is deleted and `DataBoxImpl` renamed `DataBox`.

### 4.2 Replacing compile-time inspection

- `if constexpr (tag_is_retrievable_v<...>)` → `if (db::contains<Tag>(box))`
  if the body compiles for every box; otherwise a template parameter or
  option set in the action list or metavariables (decided per site).
- `Requires<list_contains_v<...>>` overloads → one `apply` with a runtime
  branch; `Requires<size != 0>` (3 sites) → delete.
- AMR `copy_items` into a `TaggedTuple` → a snapshot box (same layout, simple
  items only); the "every mutable tag has a projector" check moves to layout
  validation.

## 5. Implementation order

Each step is one PR unless noted and passes the unit tests on its own.

Prerequisites (can land on `develop` now):

- **P1** (S). `-fno-pretty-templates` and `db::tag_key<Tag>`. Tests: equal keys
  across TUs spelling tags differently and across `RTLD_LOCAL` libraries; no
  collisions among SpECTRE tags. Run on GCC 11 and clang.
- **P2** (S–M). Debug check that `__is_base_of` matching equals matching
  along `Tag::base` chains; fix tags that differ.
- **P3** (S–M). Replace `db::get<Parallel::Tags::Metavariables>`.
- **P4** (S). `Main::pup` records the compiler, errors on mismatch.

Main steps:

1. (M) `DataBoxLayout`, `ItemOps`, registry, with unit tests. No users.
2. (M–L) `DataBoxImpl`; tests ported from `Test_DataBox.cpp`. No users.
3. (M, risky) Make `db::DataBox<tmpl::list<...>>` the shim; delete `Item.hpp`,
   `TagGraphs` and per-box member templates. Measure compile time, RSS and
   object size (SolveXcts, EvolveGhValenciaDivCleanBns) and runtime (`db::get`
   micro-benchmark, short evolution): `db::get` becomes an out-of-line call
   and hash lookup, expected negligible against µs–ms of work per element.
   The only step changing all executables; risks (reset order, subitems,
   moves) are mitigated by porting the DataBox tests in steps 1–2.
4. (S) `db::Access` → alias of `DataBoxImpl`.
5. (S–M) Startup layout validation and per-component tag check (3.5).
6. (M) `ObservationBox` as a runtime overlay.
7. (many S) Migrate signatures to `db::DataBoxImpl&`, one directory per PR,
   converting 4.2 patterns on the way. Mechanical; parallelizable.
8. (M) AMR snapshot boxes instead of `TaggedTuple`s.
9. (M) `DistributedObject`, `DgElementArrayMember`, ActionTesting hold a
   `DataBoxImpl`.
10. (S–M) Delete the shim, `tag_is_retrievable_v`, `compute_databox_type`;
    rename `DataBoxImpl` → `DataBox`; final measurements.

## 6. What this enables

- Events, triggers, AMR criteria taking `const db::DataBox&` in true virtual
  functions, replacing `call_with_dynamic_type` (60 sites) and per-box
  instantiation of every event. Likely the next-largest compile-time win.
- Actions and mutators defined in `.cpp` files.
- Later: a keyed checkpoint format, thread-safe lazy compute items.

## 7. Open questions

1. Lookup structure: flat hash map, process-wide dense ids with a per-layout
   id → slot array, or per-call-site caches? Decide from the step-3 benchmark.
2. Should `tag_is_retrievable_v` features become runtime branches by default,
   or explicit compile-time options?
3. Is "restart works if simple items are unchanged, same compiler family"
   enough, or should a keyed format be planned now?
4. Final name: `db::DataBox` (after the shim is gone) or `db::DataBoxImpl`?
5. Accept `-fno-pretty-templates` for `constexpr` keys (A), or use runtime
   mangled-name keys (C)?
