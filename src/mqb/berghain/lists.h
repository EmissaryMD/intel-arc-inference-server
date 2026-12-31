#pragma once
// Which decode lists a copy records, once for every model.
//
// A model states groups of lists: the numbers of rows its kernels are built for, whose rows one list of them takes, and what
// is true of such a list (its bits, its forms by the depth, how it finds a request's pages). Which of them a copy of so many
// requests and drafts has a use for is worked out here:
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
// knows its launches. Host arithmetic.
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "model/model_family.h"
#include "model/settings.h"

namespace mqb::berghain {

struct ListGroup {
  static constexpr uint32_t kNever = UINT32_MAX;
  using ListRow = model::ListRow;
  enum class Of : uint8_t {
    One,      // one request's own rows: a recording a request
    Any,      // the rows of any requests, which the kernels find by a table: one recording
    Places,   // several requests', computed on the buffers of those in the list: a recording a set of them
  };

  uint8_t form = 0;                 // the plug-in's number for the launches of its lists
  model::ListRole role = model::ListRole::Step;
  Of of = Of::One;
  std::vector<uint32_t> rows{};     // the numbers of rows it is built for, rising. A Keep group's: of the step whose rows are
                                    // kept; none: the most a request has in the lists of `after`
  uint32_t run = 0;                 // Any: the most rows of one request; 0: the list's
  uint32_t least = 1;               // Any: the fewest requests it is made for
  uint32_t most = kNever;           // Any: the most its kernels take
  bool by_request = false;          // Any: launches of it run once a request
  bool drafts_only = false;         // One: no list of more rows than the pending id and the copy's drafts
  bool far = false;                 // One and Any: each list twice, up to ListsAsk::far and from there on (ListRow::far)
  uint32_t from = 0, upto = 0;      // ListRow's
  bool exact = true, logits = true, whole = false;
  uint32_t variants = 1;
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
    std::function<bool(uint32_t rows, std::span<const uint8_t> deal)> built{};   // its kernels are there
  } places{};

  // Keep: a list for every number of kept rows, or one for any number.
  bool each = false;
  // Keep and Settle: only beside a list this holds for (none: always).
  std::function<bool(const ListRow& list, uint8_t form)> after{};
  // Best: whether the best ids of so many rows can be read (none: of any number).
  std::function<bool(uint32_t rows)> readable{};
};

// What a copy is made for.
struct ListsAsk {
  uint32_t requests = 1;
  uint32_t a_card = 8;          // the requests one card takes at once
  uint32_t draft_most = 0;      // the drafts a step verifies at most
  bool deterministic = false;   // only lists whose rows have the plain step's bits
  uint32_t step_rows = UINT32_MAX;   // the most rows of a step that what stands beside the model takes (model::CopyAsk)
  uint32_t far = 0;             // the position from which on the model reads a row's keys in another form (the settings' far_steps)
  const model::ShortHead* short_head = nullptr;   // the settings', where the copy holds one
};

struct ListTable {
  struct Made {
    uint8_t form = 0;
  };
  std::vector<model::ListRow> rows;
  std::vector<Made> made;       // [rows.size()]
  // The first list of a form; UINT32_MAX: there is none.
  uint32_t find(uint8_t form) const;
  bool has(uint8_t form) const { return find(form) != UINT32_MAX; }
};

// The lists that compute rows stand first, in the order of their groups.
ListTable list_table(std::span<const ListGroup> groups, const ListsAsk& ask);

// from, from + 1 .. to, as ListGroup::rows takes them.
std::vector<uint32_t> rows_from(uint32_t from, uint32_t to);

}  // namespace mqb::berghain
