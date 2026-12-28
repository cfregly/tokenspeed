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

#include "scheduler/operations/admission.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "fsm/forward_states.h"
#include "fsm/pd_events.h"
#include "utils.h"

namespace tokenspeed {

void OrderHostPagesToCopy(std::vector<std::pair<std::int32_t, std::int32_t>>& copies) {
    if (copies.size() <= 1) {
        return;
    }
    std::vector<std::pair<std::int32_t, std::int32_t>> ordered;
    ordered.reserve(copies.size());
    std::vector<std::pair<std::int32_t, std::int32_t>> pending = std::move(copies);
    std::vector<std::pair<std::int32_t, std::int32_t>> next_pending;
    next_pending.reserve(pending.size());
    std::unordered_set<std::int32_t> pending_sources;
    pending_sources.reserve(pending.size());
    while (!pending.empty()) {
        pending_sources.clear();
        for (const auto& [src, dst] : pending) {
            (void)dst;
            pending_sources.insert(src);
        }
        next_pending.clear();
        bool progressed = false;
        for (const auto& entry : pending) {
            if (!pending_sources.contains(entry.second)) {
                ordered.push_back(entry);
                progressed = true;
            } else {
                next_pending.push_back(entry);
            }
        }
        if (!progressed) {
            // Remaining pure cycle (e.g., p1 <-> p3): HostCacheStorage::copy_blocks
            // breaks cycles with a temporary scratch buffer.
            ordered.insert(ordered.end(), next_pending.begin(), next_pending.end());
            break;
        }
        std::swap(pending, next_pending);
    }
    copies = std::move(ordered);
}

namespace {

void eraseCopiesTo(std::vector<std::pair<std::int32_t, std::int32_t>>& copies, std::int32_t destination) {
    std::erase_if(copies, [destination](const std::pair<std::int32_t, std::int32_t>& entry) {
        return entry.second == destination;
    });
}

void recordDeviceGroupPages(ExecutionPlan& plan, const std::string& group_name,
                            std::span<const std::int32_t> new_page_ids,
                            std::span<const std::pair<std::int32_t, std::int32_t>> page_copies) {
    auto& pending = plan.pages_to_zero[group_name];
    auto& copies = plan.pages_to_copy[group_name];
    for (const std::int32_t page : new_page_ids) {
        _assert(std::ranges::find(copies, page, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                "a copy destination is never zeroed");
    }
    pending.insert(pending.end(), new_page_ids.begin(), new_page_ids.end());
    for (auto [source, destination] : page_copies) {
        _assert(std::ranges::find(copies, destination, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                "a plan writes each copy destination once");
        _assert(std::ranges::find(pending, destination) == pending.end(), "a copy destination is never zeroed");
        if (const auto earlier = std::ranges::find(copies, source, &std::pair<std::int32_t, std::int32_t>::second);
            earlier != copies.end()) {
            source = earlier->first;
            if (source == destination) {
                continue;
            }
        }
        copies.emplace_back(source, destination);
    }
}

void pruneStaleHostCopyDestination(ExecutionPlan& plan, const std::string& group_name, const BlockPool* host_pool,
                                   std::uint32_t group_id, std::vector<std::pair<std::int32_t, std::int32_t>>& copies,
                                   std::int32_t page, const char* live_conflict_message) {
    if (const auto tracked = plan.TrackedHostCopyGeneration(group_name, page)) {
        _assert(host_pool != nullptr && !IsHostBlockLive(*host_pool, group_id, page, tracked), live_conflict_message);
        eraseCopiesTo(copies, page);
        plan.UntrackHostCopyDestination(group_name, page);
    } else if (plan.TrackedHostCopyDestinationCount(group_name) < copies.size()) {
        eraseCopiesTo(copies, page);
    }
}

void recordHostGroupPages(ExecutionPlan& plan, const std::string& group_name, const BlockPool* host_pool,
                          std::uint32_t group_id, std::span<const std::int32_t> new_page_ids,
                          std::span<const std::pair<std::int32_t, std::int32_t>> page_copies) {
    auto& pending = plan.pages_to_zero[group_name];
    auto& copies = plan.host_pages_to_copy[group_name];
    // The runtime copies before it zeroes: a page both copied into and zeroed
    // in one plan would lose the copy. For Host-primary groups, an earlier
    // HostCompact or admission copy in this round may have targeted a block
    // that was subsequently freed and reused; validate only the touched
    // destinations here and leave unrelated entries to PruneDeadHostCopies.
    for (const std::int32_t page : new_page_ids) {
        pruneStaleHostCopyDestination(plan, group_name, host_pool, group_id, copies, page,
                                      "a copy destination is never zeroed");
    }
    pending.insert(pending.end(), new_page_ids.begin(), new_page_ids.end());
    // The runtime reads every copy's source as the plan found it, so a copy
    // from a block an earlier copy of the plan fills reads that copy's source
    // instead; composed back onto its own source, the block holds those bytes
    // already (the arena refuses a self copy).
    for (auto [source, destination] : page_copies) {
        pruneStaleHostCopyDestination(plan, group_name, host_pool, group_id, copies, destination,
                                      "a plan writes each copy destination once");
        _assert(std::ranges::find(pending, destination) == pending.end(), "a copy destination is never zeroed");
        bool compose_from_earlier = false;
        if (const auto tracked_src = plan.TrackedHostCopyGeneration(group_name, source)) {
            if (host_pool != nullptr && !IsHostBlockLive(*host_pool, group_id, source, tracked_src)) {
                eraseCopiesTo(copies, source);
                plan.UntrackHostCopyDestination(group_name, source);
            } else {
                compose_from_earlier = true;
            }
        } else if (plan.TrackedHostCopyDestinationCount(group_name) < copies.size()) {
            compose_from_earlier = true;
        }
        if (compose_from_earlier) {
            if (const auto earlier = std::ranges::find(copies, source, &std::pair<std::int32_t, std::int32_t>::second);
                earlier != copies.end()) {
                source = earlier->first;
                if (source == destination) {
                    continue;
                }
            }
        }
        copies.emplace_back(source, destination);
        if (host_pool != nullptr) {
            if (const auto loc = host_pool->ResolveCacheBlockLocation(group_id, destination)) {
                plan.TrackHostCopyDestination(group_name, destination, host_pool->OccupiedGeneration(*loc));
            }
        }
    }
}

}  // namespace

bool IsHostBlockLive(const BlockPool& host_pool, std::uint32_t group_id, std::int32_t page,
                     std::optional<std::uint64_t> expected_generation) {
    const auto loc = host_pool.ResolveCacheBlockLocation(group_id, page);
    if (!loc || !host_pool.IsOccupied(*loc) || host_pool.BoundGroup(loc->lcm_block_id) != group_id) {
        return false;
    }
    return !expected_generation || host_pool.OccupiedGeneration(*loc) == *expected_generation;
}

void PruneDeadHostCopiesImpl(ExecutionPlan& plan, std::span<const std::string> cache_group_ids,
                             const CacheStore& store) {
    const BlockPool* const host_pool = store.HostPool();
    if (host_pool == nullptr || !store.HasHostPrimaryGroups()) {
        return;
    }
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        if (!store.IsHostPrimary(i)) {
            continue;
        }
        const std::string& group_name = cache_group_ids[i];
        const auto group_id = static_cast<std::uint32_t>(i);
        if (const auto copies_it = plan.host_pages_to_copy.find(group_name);
            copies_it != plan.host_pages_to_copy.end() && !copies_it->second.empty()) {
            std::erase_if(copies_it->second, [&](const std::pair<std::int32_t, std::int32_t>& entry) {
                const std::int32_t dst = entry.second;
                const bool dead =
                    !IsHostBlockLive(*host_pool, group_id, dst, plan.TrackedHostCopyGeneration(group_name, dst));
                if (dead) {
                    plan.UntrackHostCopyDestination(group_name, dst);
                }
                return dead;
            });
        }
        if (const auto zeroes_it = plan.pages_to_zero.find(group_name);
            zeroes_it != plan.pages_to_zero.end() && !zeroes_it->second.empty()) {
            std::erase_if(zeroes_it->second, [&](std::int32_t page) {
                return !IsHostBlockLive(*host_pool, group_id, page, std::nullopt);
            });
        }
    }
}

void RecordAdmittedPages(ExecutionPlan& plan, std::span<const std::string> cache_group_ids, const CacheStore& store,
                         const AdmissionResult& result) {
    _assert(
        result.new_page_ids.size() == cache_group_ids.size() && result.pages_to_copy.size() == cache_group_ids.size(),
        "admission page groups must match scheduler config");
    if (!store.HasHostPrimaryGroups()) [[likely]] {
        for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
            recordDeviceGroupPages(plan, cache_group_ids[i], result.new_page_ids[i], result.pages_to_copy[i]);
        }
        return;
    }
    const BlockPool* const host_pool = store.HostPool();
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        if (store.IsHostPrimary(i)) {
            recordHostGroupPages(plan, cache_group_ids[i], host_pool, static_cast<std::uint32_t>(i),
                                 result.new_page_ids[i], result.pages_to_copy[i]);
        } else {
            recordDeviceGroupPages(plan, cache_group_ids[i], result.new_page_ids[i], result.pages_to_copy[i]);
        }
    }
}

std::size_t RecordHostCompactionCopies(
    ExecutionPlan& plan, std::span<const std::string> cache_group_ids, const BlockPool& host_pool,
    std::span<const std::vector<std::pair<std::int32_t, std::int32_t>>> host_pages_to_copy) {
    _assert(host_pages_to_copy.size() == cache_group_ids.size(), "compaction copy groups must match scheduler config");
    std::size_t total_moves = 0;
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        const auto& moves = host_pages_to_copy[i];
        if (moves.empty()) {
            continue;
        }
        const std::string& group_name = cache_group_ids[i];
        const auto group_id = static_cast<std::uint32_t>(i);
        auto& copies = plan.host_pages_to_copy[group_name];
        const std::size_t initial_size = copies.size();
        std::vector<std::uint8_t> alive(initial_size, 1);
        alive.reserve(initial_size + moves.size());
        std::unordered_map<std::int32_t, std::size_t> dst_to_idx;
        dst_to_idx.reserve(initial_size + moves.size());
        bool has_tombstones = false;
        for (std::size_t idx = 0; idx < initial_size; ++idx) {
            const auto [it, inserted] = dst_to_idx.emplace(copies[idx].second, idx);
            if (!inserted) {
                alive[it->second] = 0;
                has_tombstones = true;
                it->second = idx;
            }
        }

        for (auto [source, destination] : moves) {
            // If an earlier abort or eviction in this round freed `destination`
            // after an earlier compaction wrote it, that earlier copy is dead.
            if (const auto existing_dst = dst_to_idx.find(destination); existing_dst != dst_to_idx.end()) {
                alive[existing_dst->second] = 0;
                dst_to_idx.erase(existing_dst);
                has_tombstones = true;
            }
            plan.UntrackHostCopyDestination(group_name, destination);
            if (const auto earlier = dst_to_idx.find(source); earlier != dst_to_idx.end()) {
                const std::size_t earlier_idx = earlier->second;
                const std::int32_t intermediate = copies[earlier_idx].second;
                source = copies[earlier_idx].first;
                // `earlier->second` (`source`) has just been vacated and freed
                // back to HostPool; remove the superseded hop so a later
                // allocation of that slot in the same round sees no stale copy.
                plan.UntrackHostCopyDestination(group_name, intermediate);
                alive[earlier_idx] = 0;
                dst_to_idx.erase(earlier);
                has_tombstones = true;
                if (source == destination) {
                    continue;
                }
            }
            const std::size_t new_idx = copies.size();
            copies.emplace_back(source, destination);
            alive.push_back(1);
            dst_to_idx.emplace(destination, new_idx);
            if (const auto loc = host_pool.ResolveCacheBlockLocation(group_id, destination)) {
                plan.TrackHostCopyDestination(group_name, destination, host_pool.OccupiedGeneration(*loc));
            }
            ++total_moves;
        }

        if (has_tombstones) {
            std::size_t write = 0;
            for (std::size_t read = 0; read < copies.size(); ++read) {
                if (alive[read] != 0) {
                    if (write != read) {
                        copies[write] = copies[read];
                    }
                    ++write;
                }
            }
            copies.resize(write);
        }
    }
    return total_moves;
}

StepCopyIns StepCopyInsOf(Request& request, const RequestProgress& progress, std::optional<CopyInPoint> copy_in_point) {
    // The publication of a prompt end the owner keeps writing past spends the
    // copy-in blocks the request holds for it; no other admission does. The
    // request holds them from the admission that reserves for the point
    // (copy_in_point) to the one that spends them, and a compaction in
    // between moves them with their slots.
    const bool copies_in = progress.completed_pages && progress.completed_pages->tail &&
                           progress.completed_pages->owner_tail == OwnerTail::kCopiedIn;
    const std::span<std::vector<CacheBlockRef>> held =
        copies_in || copy_in_point ? std::span<std::vector<CacheBlockRef>>(request.CopyInBlocksRef())
                                   : std::span<std::vector<CacheBlockRef>>{};
    return StepCopyIns{.held = held, .spent = copies_in ? held : std::span<std::vector<CacheBlockRef>>{}};
}

bool OthersHoldPages(std::span<const std::unique_ptr<Request>> requests, const Request& request) {
    return std::ranges::any_of(requests, [&request](const std::unique_ptr<Request>& other) {
        return other.get() != &request && other->HoldsPages();
    });
}

bool PdTransferInFlight(Role role, const Request& request) {
    switch (role) {
        case Role::kD:
            return request.IsAnyOf<fsm::RemotePrefilling, fsm::PdTransferring>();
        case Role::kP:
            // Every page-holding state but Finishing, PdTransferring
            // included: SucceededEvent moves a request to Finishing once the
            // peer has read its pages.
            return request.HoldsPages() && !request.Is<fsm::Finishing>();
        case Role::kFused:
            return request.Is<fsm::PdTransferring>();
    }
    return false;
}

}  // namespace tokenspeed
