#pragma once
// Whether the lists a copy decodes with compute the same rows on its cards as they are now. The plain step reads a text one
// id at a time; every other list the rounds may pick reads the same ids at the same positions, over as many requests as it is
// for, and gives each row's logits and best id as the plain step did: the same bits where the model says so of the list
// (model::ListRow::exact), else nearly the same. A list that hands experts to the CPU reads on until they lie on the cards, so
// both of its forms run. Every request's own plain step is among them.
#include <cstdint>
#include <optional>
#include <string>

#include "mqb/engine/copy.h"

namespace mqb::serve {

// What differs, in words; none: the lists agree. Between requests: every request of the copy is reset behind it.
// `vocab_used`: the ids below which a text's lie. Not among them: draft trees and lists for positions a short text does not
// reach.
std::optional<std::string> lists_differ(engine::Copy& copy, uint32_t vocab_used);

}  // namespace mqb::serve
