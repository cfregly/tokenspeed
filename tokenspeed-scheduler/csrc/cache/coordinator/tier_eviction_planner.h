// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

// TierEvictionPlanner: block-by-block placement on a lower tier (the Host's
// AcquireHostBlocks, the Disk's AcquireDiskBlocks). Free capacity first; then
// the tier's entries in eviction order (access epoch, an aged checkpoint at
// its retention rank, then boundary tier and position) are tried against a
// shadow of the pool until the demand fits, a State checkpoint taking its
// unpinned State siblings at the same boundary along, and Minimize restores
// every victim the demand can do without, newest first. Planning changes
// nothing; the caller evicts the victims and allocates.
// With Disk, Host placement first reclaims dead entries and usable Device
// duplicates, then safe Disk-clean copies, before ordinary dirty candidates.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "cache/cache_group.h"
#include "cache/coordinator/admission_history.h"
#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/boundary_tree.h"

namespace tokenspeed {

class TierEvictionPlanner {
public:
    struct Member {
        std::uint32_t group_id;
        CacheBlockLocation location;
    };
    struct VictimSet {
        std::vector<Member> members;
    };
    struct Stats {
        // Prefix-index enumerations, including groups that can donate capacity.
        std::size_t group_scans{0};
        // Unpinned entries visited while collecting replacement candidates.
        std::size_t block_candidates{0};
        // Distinct parents whose occupancy was simulated during replacement.
        std::size_t parent_candidates{0};
    };

    // `pool` is `tier`'s pool; `tier` selects the checkpoint retention ranks.
    TierEvictionPlanner(const CacheStore& store, const AdmissionHistory& history, const BlockPool& pool, CacheTier tier)
        : store_{store},
          groups_{store.Groups()},
          pool_{pool},
          plan_{pool, store.Groups()},
          tier_{tier},
          enforce_host_prefix_closure_{tier == CacheTier::kHost && store.UsesSlru() && store.HasPrefixClosedGroups()},
          aging_{history.CheckpointAgingFor(tier)},
          candidates_{enforce_host_prefix_closure_
                          ? CacheEvictionCandidates::ForHostLeaves(store.Groups(), pool, aging_)
                          : CacheEvictionCandidates{store.Groups(), pool, aging_}} {}
    virtual ~TierEvictionPlanner() = default;
    TierEvictionPlanner(const TierEvictionPlanner&) = delete;
    TierEvictionPlanner& operator=(const TierEvictionPlanner&) = delete;

    bool Fits(std::span<const BlockPlacementDemand> block_demands) const { return plan_.Fits(block_demands); }

    // Counts an entry as gone in the shadow (a victim a caller chose).
    void Seed(std::uint32_t group_id, CacheBlockLocation location) {
        takeLocation(group_id, location);
        if (enforce_host_prefix_closure_) {
            seeded_locations_.emplace_back(group_id, location);
            if (copy_cursor_) {
                copy_cursor_->NotifyTaken(group_id, location);
            }
            if (groups_[group_id].Matcher().IsPrefixClosed()) {
                if (const BoundaryTree::Node* node = groups_[group_id].Index().BoundaryOf(pool_, location)) {
                    seeded_closed_nodes_.insert(node);
                }
            }
        }
    }

    using VictimSkipPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    // Single-shot whole-demand placement. Uses the parent-fit fast path when no
    // prior Seed/copy victims exist on the planner; falls back to Fit() when
    // ineligible. Must not be followed by another Fit call on the same planner.
    bool FitWhole(std::span<const BlockPlacementDemand> block_demands) {
        _assert(!used_parent_fit_, "FitWhole cannot follow a parent-fit selection on the same planner");
        _assert(!rolled_back_, "FitWhole cannot follow RollbackVictimsTo on the same planner");
        if (plan_.Fits(block_demands)) {
            return true;
        }
        if (taken_.empty() && victims_.empty() && !hasNextCopy()) {
            ParentFitOutcome outcome = planParentFit(block_demands);
            if (outcome.status == ParentFitStatus::kFit) {
                used_parent_fit_ = true;
                parent_fit_group_scans_ = outcome.eviction.group_scans;
                parent_fit_block_candidates_ = outcome.eviction.block_candidates;
                victims_.reserve(outcome.eviction.entries.size());
                for (const ParentFitEviction::Entry& entry : outcome.eviction.entries) {
                    VictimSet set;
                    set.members.reserve(entry.num_members);
                    for (std::size_t i = 0; i < entry.num_members; ++i) {
                        const auto& [group_id, location] = outcome.eviction.members[entry.first_member + i];
                        takeLocation(group_id, location);
                        set.members.push_back({group_id, location});
                    }
                    victims_.push_back(std::move(set));
                }
                _assert(plan_.Fits(block_demands), "parent-fit selection must satisfy the demand");
                return true;
            }
            if (outcome.status == ParentFitStatus::kImpossible) {
                return false;
            }
        }
        return Fit(block_demands);
    }

    // Takes victims until the demand fits; false when the tier cannot fund it.
    bool Fit(std::span<const BlockPlacementDemand> block_demands, const VictimSkipPredicate& skip_victim = {}) {
        _assert(!used_parent_fit_, "incremental Fit cannot follow a parent-fit FitWhole");
        _assert(!rolled_back_, "Fit cannot follow RollbackVictimsTo on the same planner");
        const CacheEvictionCandidates::LocationSet no_request_reclaims{&scratch_};
        return plan_.SelectUntilFits(block_demands, [&] {
            while (const auto copy = nextCopy()) {
                VictimSet set;
                for (const auto& [group, location] : copy->members) {
                    if (taken_.contains(location)) continue;
                    takeLocation(group, location);
                    set.members.push_back({group, location});
                }
                if (set.members.empty()) continue;
                victims_.push_back(std::move(set));
                return true;
            }
            while (const auto candidate = nextCandidate(no_request_reclaims, skip_victim)) {
                if (taken_.contains(candidate->location)) continue;
                if (skip_victim && skip_victim(candidate->group_id, candidate->location)) continue;
                VictimSet set;
                const auto take = [&](std::uint32_t group_id, CacheBlockLocation location) {
                    takeLocation(group_id, location);
                    set.members.push_back({group_id, location});
                };
                take(candidate->group_id, candidate->location);
                // State eviction takes the other unpinned State groups at this boundary.
                if (store_.GroupIsState(candidate->group_id)) {
                    const auto key = groups_[candidate->group_id].Index().KeyOf(pool_, candidate->location);
                    store_.ForEachBoundaryKey(*key, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& sibling_key) {
                        if (!store_.GroupIsState(i)) return;
                        const auto sibling = groups_[i].Index().Inspect(pool_, sibling_key);
                        if (sibling && !sibling->pinned && !taken_.contains(sibling->location) &&
                            !(skip_victim && skip_victim(groups_[i].Id(), sibling->location))) {
                            take(groups_[i].Id(), sibling->location);
                        }
                    });
                }
                victims_.push_back(std::move(set));
                return true;
            }
            return false;
        });
    }

    // Restores victims appended after `victim_count` (e.g. after a failed
    // incremental Fit() before calling Minimize()). Must not be followed by Fit().
    void RollbackVictimsTo(std::size_t victim_count) {
        _assert(victim_count <= victims_.size(), "rollback target exceeds recorded victims");
        rolled_back_ = true;
        for (std::size_t i = victims_.size(); i > victim_count; --i) {
            for (const Member& m : victims_[i - 1].members) {
                plan_.Restore(m.group_id, m.location);
            }
        }
        victims_.resize(victim_count);
    }

    void Minimize(std::span<const BlockPlacementDemand> block_demands) {
        if (!enforce_host_prefix_closure_) {
            victims_ = plan_.Minimize(std::move(victims_), block_demands);
            return;
        }
        // Reverse order decides parents before children: never restore a
        // prefix-closed KV child whose parent stayed evicted (or was pre-seeded
        // as evicted).
        FlatHashSet<const BoundaryTree::Node*> evicted_closed_nodes{&scratch_};
        for (auto it = victims_.rbegin(); it != victims_.rend(); ++it) {
            if (it->members.empty()) continue;
            bool parent_evicted = false;
            for (const Member& m : it->members) {
                if (!groups_[m.group_id].Matcher().IsPrefixClosed()) continue;
                const BoundaryTree::Node* node = groups_[m.group_id].Index().BoundaryOf(pool_, m.location);
                if (node != nullptr && node->parent != nullptr &&
                    (evicted_closed_nodes.contains(node->parent) || seeded_closed_nodes_.contains(node->parent))) {
                    parent_evicted = true;
                    break;
                }
            }
            if (!parent_evicted) {
                for (const Member& m : it->members) plan_.Restore(m.group_id, m.location);
                if (plan_.Fits(block_demands)) {
                    it->members.clear();
                    continue;
                }
                for (const Member& m : it->members) plan_.Remove(m.group_id, m.location);
            }
            for (const Member& m : it->members) {
                if (groups_[m.group_id].Matcher().IsPrefixClosed()) {
                    if (const BoundaryTree::Node* node = groups_[m.group_id].Index().BoundaryOf(pool_, m.location)) {
                        evicted_closed_nodes.insert(node);
                    }
                }
            }
        }
        std::erase_if(victims_, [](const VictimSet& set) { return set.members.empty(); });
    }
    const std::vector<VictimSet>& Victims() const { return victims_; }
    std::vector<VictimSet> TakeVictims() { return std::move(victims_); }
    Stats GetStats() const {
        if (used_parent_fit_) {
            return {.group_scans = parent_fit_group_scans_,
                    .block_candidates = parent_fit_block_candidates_,
                    .parent_candidates = plan_.TouchedParents()};
        }
        return {.group_scans = candidates_.GroupScans(),
                .block_candidates = candidates_.ScannedCandidates() + unlocked_candidates_,
                .parent_candidates = plan_.TouchedParents()};
    }

protected:
    // Virtual so that tests can compare the parent-fit shortcut against the
    // full candidate walk on identical tier state.
    virtual ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands) const {
        alignas(std::max_align_t) std::byte empty_buf[64];
        std::pmr::monotonic_buffer_resource empty_arena{empty_buf, sizeof(empty_buf)};
        const CacheEvictionCandidates::LocationSet empty_locations{&empty_arena};
        return PlanParentFitEviction(store_, pool_, block_demands, aging_, empty_locations,
                                     std::span<const CacheEvictionCandidates::Candidate>{}, empty_locations,
                                     /*expand_state_siblings=*/true);
    }

private:
    static bool candidateAfter(const CacheEvictionCandidates::Candidate& lhs,
                               const CacheEvictionCandidates::Candidate& rhs) {
        return CacheEvictionCandidates::Before(rhs, lhs);
    }

    // Exposes a closed-group Host parent whose last Host child just left in the
    // shadow plan, pushing its unpinned closed-group Host entries into `unlocked_`.
    void unlockClosedParent(const BoundaryTree::Node* parent) {
        store_.ForEachClosedBoundaryKey(*parent, [&](std::size_t g, const CacheKey& key) {
            const CacheGroup& group = groups_[g];
            const std::optional<CacheBlockLocation> loc = group.Index().LocationOf(pool_, key);
            if (!loc || taken_.contains(*loc)) {
                return;
            }
            const std::optional<PrefixCacheIndex::EvictionCandidate> entry =
                group.Index().UnpinnedCandidateAt(pool_, *loc);
            if (!entry) {
                return;
            }
            unlocked_.push_back(CacheEvictionCandidates::MakeCandidate(group, *entry));
            std::ranges::push_heap(unlocked_, candidateAfter);
            ++unlocked_candidates_;
        });
    }

    void takeLocation(std::uint32_t group_id, CacheBlockLocation location) {
        taken_.insert(location);
        plan_.Remove(group_id, location);
        if (!enforce_host_prefix_closure_) {
            return;
        }
        const BoundaryTree::Node* node = groups_[group_id].Index().BoundaryOf(pool_, location);
        if (node == nullptr) {
            return;
        }
        std::int32_t& rem_entries = *remaining_host_entries_.TryEmplace(node, node->Entries(BoundaryTree::kHost)).first;
        if (rem_entries > 0) {
            --rem_entries;
        }
        if (rem_entries == 0 && node->PendingHostStores() == 0 && node->parent != nullptr) {
            const BoundaryTree::Node* parent = node->parent;
            std::int32_t& rem_children = *remaining_host_children_.TryEmplace(parent, parent->children_on_host).first;
            if (rem_children > 0) {
                --rem_children;
                if (rem_children == 0) {
                    newly_exposed_parents_.push_back(parent);
                }
            }
        }
    }

    std::optional<CacheEvictionCandidates::Candidate> nextCandidate(
        const CacheEvictionCandidates::LocationSet& no_request_reclaims, const VictimSkipPredicate& skip_victim) {
        const auto is_taken = [&](CacheBlockLocation location) { return taken_.contains(location); };
        if (!enforce_host_prefix_closure_) {
            return candidates_.Next({}, taken_, no_request_reclaims, is_taken);
        }
        if (!newly_exposed_parents_.empty()) {
            for (const BoundaryTree::Node* parent : newly_exposed_parents_) {
                unlockClosedParent(parent);
            }
            newly_exposed_parents_.clear();
        }
        while (true) {
            if (buffered_candidate_ &&
                (taken_.contains(buffered_candidate_->location) ||
                 (skip_victim && skip_victim(buffered_candidate_->group_id, buffered_candidate_->location)))) {
                buffered_candidate_.reset();
            }
            while (!unlocked_.empty() &&
                   (taken_.contains(unlocked_.front().location) ||
                    (skip_victim && skip_victim(unlocked_.front().group_id, unlocked_.front().location)))) {
                std::ranges::pop_heap(unlocked_, candidateAfter);
                unlocked_.pop_back();
            }
            if (!buffered_candidate_) {
                const PrefixCacheIndex::EvictionRank limit =
                    unlocked_.empty()
                        ? PrefixCacheIndex::EvictionRank{.slru_tier = 1,
                                                         .epoch = std::numeric_limits<std::uint64_t>::max()}
                        : unlocked_.front().Rank();
                while (true) {
                    const auto candidate = candidates_.NextUpToRank(limit, {}, taken_, no_request_reclaims, is_taken);
                    if (!candidate) {
                        break;
                    }
                    if (taken_.contains(candidate->location)) {
                        continue;
                    }
                    if (skip_victim && skip_victim(candidate->group_id, candidate->location)) {
                        continue;
                    }
                    buffered_candidate_ = *candidate;
                    break;
                }
            }
            if (!buffered_candidate_ && unlocked_.empty()) {
                return std::nullopt;
            }
            if (buffered_candidate_ &&
                (unlocked_.empty() || CacheEvictionCandidates::Before(*buffered_candidate_, unlocked_.front()))) {
                return std::exchange(buffered_candidate_, std::nullopt);
            }
            std::ranges::pop_heap(unlocked_, candidateAfter);
            const CacheEvictionCandidates::Candidate chosen = unlocked_.back();
            unlocked_.pop_back();
            return chosen;
        }
    }

    void ensureCopyCursor() {
        if (copies_initialized_) return;
        copies_initialized_ = true;
        if (tier_ == CacheTier::kHost && store_.DiskPool() != nullptr && store_.HostPool() != nullptr) {
            copy_cursor_ = std::make_unique<HostCopyCursor>(store_, /*disk_clean_only=*/false,
                                                            /*auto_record_taken=*/true);
            for (const auto& [group_id, location] : seeded_locations_) {
                copy_cursor_->NotifyTaken(group_id, location);
            }
        }
    }

    bool hasNextCopy() {
        ensureCopyCursor();
        if (peeked_copy_.has_value()) return true;
        if (!copy_cursor_) return false;
        peeked_copy_ = copy_cursor_->Next();
        return peeked_copy_.has_value();
    }

    std::optional<HostCopyVictim> nextCopy() {
        ensureCopyCursor();
        if (peeked_copy_.has_value()) {
            auto copy = std::move(peeked_copy_);
            peeked_copy_.reset();
            return copy;
        }
        if (!copy_cursor_) return std::nullopt;
        return copy_cursor_->Next();
    }

    const CacheStore& store_;
    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    CacheEvictionPlan plan_;
    CacheTier tier_;
    bool enforce_host_prefix_closure_{false};
    CheckpointAging aging_;
    bool copies_initialized_{false};
    bool used_parent_fit_{false};
    bool rolled_back_{false};
    std::size_t parent_fit_group_scans_{0};
    std::size_t parent_fit_block_candidates_{0};
    std::unique_ptr<HostCopyCursor> copy_cursor_;
    std::optional<HostCopyVictim> peeked_copy_;
    CacheEvictionCandidates candidates_;
    // Holds taken_'s slots until the planner dies, first in the planner's own
    // raw buffer (left uninitialized: only the arena writes it), so a small
    // placement calls no allocator for it.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buffer_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buffer_, sizeof(scratch_buffer_)};
    CacheEvictionCandidates::LocationSet taken_{&scratch_};
    // Host SLRU prefix-closure state (empty when enforce_host_prefix_closure_ is false).
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> remaining_host_entries_{&scratch_};
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> remaining_host_children_{&scratch_};
    FlatHashSet<const BoundaryTree::Node*> seeded_closed_nodes_{&scratch_};
    std::vector<std::pair<std::uint32_t, CacheBlockLocation>> seeded_locations_;
    std::vector<const BoundaryTree::Node*> newly_exposed_parents_;
    std::vector<CacheEvictionCandidates::Candidate> unlocked_;
    std::size_t unlocked_candidates_{0};
    std::optional<CacheEvictionCandidates::Candidate> buffered_candidate_;
    std::vector<VictimSet> victims_;
};

// Per-group placement demands over each group's buckets, all zero.
inline std::vector<BlockPlacementDemand> EmptyBlockDemands(const CacheStore& store) {
    std::vector<BlockPlacementDemand> demands(store.Groups().size());
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        demands[i].blocks_by_bucket.resize(store.Groups()[i].Allocator().ShardCount());
    }
    return demands;
}

}  // namespace tokenspeed
