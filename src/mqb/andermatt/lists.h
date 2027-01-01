#pragma once
// Which decode lists a copy records, once for every model.
//
// A model states groups of lists: the numbers of rows its kernels are built for, whose rows one list of them takes, and what
// is true of such a list (its bits, its forms by the depth, how it finds a request's pages, which copies its kernels are
// for). Which of them a copy of so many cards, requests and drafts has a use for is worked out here:
//   - a group stands where the copy has the drafter it is for, no more cards, requests or drafts than it takes, and its kernels;
//   - a list that no step of the copy fills past the next smaller one is left out;
//   - a list whose launches run once a request is recorded for up to a card's requests and once more for a step of more, so
//     that a step of few pays for few;
//   - where the rows are computed on the requests' own buffers, which request gets which rows: a recording for each set of a
//     few requests, and past them a place for every request of the copy;
//   - where the copy holds a shorter head, which may miss the whole one's winner, each list that computes rows stands in every
//     form of its head: with rows of logits, with them and the shorter head's ids, and with those ids alone. So an id whose
//     row no request reads comes from one head, whichever list its request steps in and whoever steps beside it;
//   - lists that keep rows are there where a list whose rows they keep is, and the best ids of a step's rows for every number
//     of rows a step has.
// The table a round picks from (model::ListRow) comes out, and beside each list the group's `form`, by which the plug-in
// knows its launches and finds its lists. Host arithmetic.
#include <algorithm>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "model/model_family.h"
#include "model/settings.h"

namespace mqb::andermatt {

// What drafts beside a copy, as its lists know it.
enum class Drafter : uint8_t {
  None,
  Head,    // the model's own head, a row behind the last one kept
  Block,   // a drafter that reads rows of the model and brings a block of drafts
};

struct ListGroup {
  static constexpr uint32_t kNever = UINT32_MAX;
  using ListRow = model::ListRow;
  enum class Of : uint8_t {
    One,      // one request's own rows: a recording a request
    Any,      // the rows of any requests, which the kernels find by a table: one recording
    Places,   // several requests', computed on the buffers of those in the list: a recording a set of them
  };
  enum class For : uint8_t { Any, NoDrafter, ADrafter, Head, Block };

  uint8_t form = 0;                 // the plug-in's number for the launches of its lists
  model::ListRole role = model::ListRole::Step;
  Of of = Of::One;
  std::vector<uint32_t> rows{};     // the numbers of rows it is built for, rising. A Keep group's: of the step whose rows are
                                    // kept; none: the most a request has in the lists of `after`
  // The copies it is for.
  For drafter = For::Any;
  uint32_t most_cards = kNever;     // its kernels, or what crosses between them, are laid out for so many at most
  uint32_t most_drafts = kNever;    // of a step
  bool alone = false;               // of one request: its kernels read K/V rows that lie side by side
  bool host_experts = true;         // where a part of the experts is computed on the host, too
  // Whether the kernels of a list of so many rows are there (none: they are), Places: with its rows dealt so, One: to the one
  // request. A Best group's: whether the best ids of so many rows can be read.
  std::function<bool(uint32_t rows, std::span<const uint8_t> deal)> built{};

  uint32_t run = 0;                 // Any: the most rows of one request; 0: the list's
  uint32_t least = 1;               // Any: the fewest requests it is made for
  uint32_t most = kNever;           // Any: the most its kernels take
  bool by_request = false;          // Any: launches of it run once a request
  bool drafts_only = false;         // One: no list of more rows than the pending id and the copy's drafts
  bool far = false;                 // One and Any: each list twice, up to ListsAsk::far and from there on (ListRow::far)
  bool first = false;               // One: the positions below `upto` are its own, a request's other lists begin there
  uint32_t from = 0, upto = 0;      // ListRow's
  bool exact = true, logits = true, whole = false;
  uint32_t variants = 1;
  bool hands_off = false;           // a second variant, where the host computes experts and takes so many rows
  bool padded = false;              // One: the rows behind a shorter run are computed too
  bool keeps_one = false;           // One: a step of one row keeps it
  bool in_order = false;            // One: without the table of pages where the copy has one request
  uint32_t grouped_from = kNever;   // from so many rows on ListRow::grouped
  uint32_t start_upto = 0;          // up to so many rows it is recorded when the copy is made; kNever: at any number

  // Places: how the rows are dealt.
  struct Places {
    uint32_t share = 0;             // the rows of a place
    uint32_t wide = 0;              // the rows of a wide place, for a request that drafts past `share`; 0: there is none
    std::vector<uint32_t> narrow{}; // the rows of a place in the lists for a step whose requests all have so few
    uint32_t sets = 0;              // up to so many requests a recording a set; past them every request has its place
    uint32_t kept_sets = 0;         // ListRow::kept_sets
  } places{};

  // Keep: a list for every number of kept rows, or one for any number.
  bool each = false;
  // Keep and Settle: only beside a list this holds for (none: always).
  std::function<bool(const ListRow& list, uint8_t form)> after{};
};

// What a copy is made for, the same for every model.
struct ListsAsk {
  uint32_t cards = 1, requests = 1;
  uint32_t a_card = 8;          // the requests one card takes at once
  Drafter drafter = Drafter::None;
  uint32_t draft_most = 0;      // the drafts a step verifies at most
  bool trees = false;           // ... which may branch
  bool host_experts = false;    // a part of the experts is computed on the host
  bool deterministic = false;   // only lists whose rows have the plain step's bits
  uint32_t step_rows = UINT32_MAX;   // the most rows of a step that what stands beside the model takes (model::CopyAsk)
  uint32_t far = 0;             // the position from which on the model reads a row's keys in another form (the settings' far_steps)
  std::span<const model::RowLimit> limits{};     // the settings', for these cards
  const model::ShortHead* short_head = nullptr;  // the settings', where the copy holds one
  std::function<bool(const std::string&)> built{};   // whether a kernel's binary is there, by its name
};
ListsAsk lists_ask(const model::CopyAsk& ask, const model::Settings& settings, uint32_t cards);

struct ListTable {
  struct Made {
    uint8_t form = 0;
  };
  std::vector<model::ListRow> rows;
  std::vector<Made> made;       // [rows.size()]
  // A form is the plug-in's enum of them.
  template <class Form>
  Form form(const model::ListKey& key) const { return Form(made.at(key.list).form); }
  // The first list of a form; UINT32_MAX: there is none.
  template <class Form>
  uint32_t find(Form form) const {
    for (uint32_t i = 0; i < made.size(); ++i)
      if (made[i].form == uint8_t(form)) return i;
    return UINT32_MAX;
  }
  template <class Form>
  bool has(Form form) const { return find(form) != UINT32_MAX; }
  // The most rows of a list of a form, of a role; 0: there is none.
  template <class Form>
  uint32_t most(Form form) const {
    uint32_t rows_ = 0;
    for (size_t i = 0; i < made.size(); ++i)
      if (made[i].form == uint8_t(form)) rows_ = std::max(rows_, rows[i].rows);
    return rows_;
  }
  uint32_t most(model::ListRole role) const;
  // The list that keeps `kept` of a request's `had` rows; throws where there is none.
  uint32_t keep_of(uint32_t had, uint32_t kept) const;
};

// The lists that compute rows stand first, in the order of their groups.
ListTable list_table(std::span<const ListGroup> groups, const ListsAsk& ask);

// A copy's table with draft trees settled: `make(trees)` is asked with them where the start wants them, and without them where
// the build has no list that takes any, as a chain may need other rows.
template <class Make>
auto settled_table(bool trees, Make make) {
  auto table = make(trees);
  if (trees && table.most(model::ListRole::Tree) == 0) table = make(false);
  return table;
}

// from, from + 1 .. to, as ListGroup::rows takes them.
std::vector<uint32_t> rows_from(uint32_t from, uint32_t to);

}  // namespace mqb::andermatt
