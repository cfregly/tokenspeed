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

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/core/block_placement_demand.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/core/host_tail_pool.h"
#include "cache/core/prefetch.h"
#include "utils.h"

namespace tokenspeed {

// Empty parents a group must open to place blocks_by_bucket[b] blocks in each
// bucket b plus any_bucket_blocks blocks in any bucket, given holes_by_bucket[b] free
// slots already in its bound parents. An opened parent gives every bucket
// packing / B slots at once, so the bucket demands share the opened parents
// rather than summing; the blocks without a fixed bucket take whatever holes the bucket
// demands leave. The pool's exact acquire, the coordinator's snapshot probe
// and the admission planner's shadow fit all answer with this one formula.
inline std::int64_t ParentsNeededForBuckets(std::span<const std::int64_t> blocks_by_bucket,
                                            std::span<const std::int64_t> holes_by_bucket,
                                            std::int64_t any_bucket_blocks, std::int64_t packing) {
    _assert(!blocks_by_bucket.empty() && blocks_by_bucket.size() == holes_by_bucket.size(),
            "bucket demand and holes must cover the same shard count");
    const auto buckets = static_cast<std::int64_t>(blocks_by_bucket.size());
    _assert(packing > 0 && (buckets == 1 || packing % buckets == 0) && any_bucket_blocks >= 0,
            "bucket count must divide the parent packing and dense demand must be non-negative");
    // Every eviction candidate asks again; one slot per parent or bucket, the
    // common geometry, skips the integer divisions.
    if (buckets == 1) [[likely]] {
        _assert(blocks_by_bucket[0] >= 0 && holes_by_bucket[0] >= 0, "bucket demand and holes must be non-negative");
        const std::int64_t total_short = blocks_by_bucket[0] + any_bucket_blocks - holes_by_bucket[0];
        if (total_short <= 0) {
            return 0;
        }
        return packing == 1 ? total_short : CeilDiv(total_short, packing);
    }
    const auto parents_for = [](std::int64_t blocks, std::int64_t slots_per_parent) {
        return slots_per_parent == 1 ? blocks : CeilDiv(blocks, slots_per_parent);
    };
    const std::int64_t per_parent = buckets == 1 ? packing : packing / buckets;
    std::int64_t parents = 0;
    std::int64_t total_need = any_bucket_blocks;
    std::int64_t total_holes = 0;
    for (std::size_t b = 0; b < blocks_by_bucket.size(); ++b) {
        _assert(blocks_by_bucket[b] >= 0 && holes_by_bucket[b] >= 0, "bucket demand and holes must be non-negative");
        const std::int64_t short_by = std::max<std::int64_t>(blocks_by_bucket[b] - holes_by_bucket[b], 0);
        parents = std::max(parents, parents_for(short_by, per_parent));
        total_need += blocks_by_bucket[b];
        total_holes += holes_by_bucket[b];
    }
    const std::int64_t total_short = std::max<std::int64_t>(total_need - total_holes, 0);
    return std::max(parents, parents_for(total_short, packing));
}

// Where pairs of blocks go when a pair's two blocks must share a bucket but
// which bucket is free to choose (a tail block an admission allocates beside
// its copy-in block): one pair at a time, into the bucket with the most holes
// left over after blocks_by_bucket -- the blocks wanted per bucket so far, the pairs
// before it included -- the lowest such bucket on ties. Under
// ParentsNeededForBuckets no other choice needs fewer parents: the pairs add
// the same blocks to the total whatever buckets they take, and filling the
// least short bucket first keeps the largest bucket shortfall as small as it
// can be.
inline std::size_t NextPairBucket(std::span<const std::int64_t> blocks_by_bucket,
                                  std::span<const std::int64_t> holes_by_bucket) {
    _assert(!blocks_by_bucket.empty() && blocks_by_bucket.size() == holes_by_bucket.size(),
            "bucket demand and holes must cover the same shard count");
    std::size_t best = 0;
    for (std::size_t b = 1; b < blocks_by_bucket.size(); ++b) {
        if (holes_by_bucket[b] - blocks_by_bucket[b] > holes_by_bucket[best] - blocks_by_bucket[best]) {
            best = b;
        }
    }
    return best;
}

// The bucket each pair in block_demand takes (NextPairBucket).
inline std::vector<std::int32_t> AssignPairBuckets(const BlockPlacementDemand& block_demand,
                                                   std::span<const std::int64_t> holes_by_bucket) {
    _assert(block_demand.same_bucket_pairs >= 0, "pair demand must be non-negative");
    std::vector<std::int64_t> blocks_with_pairs = block_demand.blocks_by_bucket;
    std::vector<std::int32_t> buckets;
    buckets.reserve(static_cast<std::size_t>(block_demand.same_bucket_pairs));
    for (std::int64_t pair = 0; pair < block_demand.same_bucket_pairs; ++pair) {
        const std::size_t bucket = NextPairBucket(blocks_with_pairs, holes_by_bucket);
        blocks_with_pairs[bucket] += 2;
        buckets.push_back(static_cast<std::int32_t>(bucket));
    }
    return buckets;
}

inline std::span<const std::int64_t> BlocksByBucketWithPairs(const BlockPlacementDemand& block_demand,
                                                             std::span<const std::int64_t> holes_by_bucket,
                                                             std::span<std::int64_t> scratch) {
    if (block_demand.same_bucket_pairs == 0) return block_demand.blocks_by_bucket;
    _assert(block_demand.same_bucket_pairs > 0 && scratch.size() == block_demand.blocks_by_bucket.size(),
            "pairs need one scratch entry per bucket");
    std::ranges::copy(block_demand.blocks_by_bucket, scratch.begin());
    for (std::int64_t pair = 0; pair < block_demand.same_bucket_pairs; ++pair) {
        scratch[NextPairBucket(scratch, holes_by_bucket)] += 2;
    }
    return scratch;
}

inline std::int64_t ParentsNeededForBucketsAndPairs(const BlockPlacementDemand& block_demand,
                                                    std::span<const std::int64_t> holes_by_bucket, std::int64_t packing,
                                                    std::span<std::int64_t> scratch) {
    const auto blocks = BlocksByBucketWithPairs(block_demand, holes_by_bucket, scratch);
    return ParentsNeededForBuckets(blocks, holes_by_bucket, block_demand.any_bucket_blocks, packing);
}

// Physical LCM placement only. It deliberately has no cache key, LRU node,
// CacheBlock pointer, or ownership count.
class BlockPool {
public:
    struct ReleaseCounts {
        std::uint64_t child_slots{0};
        std::uint64_t parents{0};
    };
    // Request-Affinity hint pairing a parent ID with the monotonic binding
    // generation recorded when that parent was bound from free_parent_ids_.
    // Prevents ABA misrouting when a parent is emptied and rebound to a
    // different request or group.
    struct AffinityHint {
        std::int32_t parent_id{0};
        std::uint64_t binding_generation{0};

        bool operator==(const AffinityHint&) const = default;
    };
    ReleaseCounts Released(std::uint32_t group_id) const noexcept { return placement(group_id).released; }

    explicit BlockPool(std::int32_t num_lcm_blocks, std::vector<std::int32_t> slots_per_group,
                       std::optional<HostTailConfig> tails = std::nullopt)
        : tails_(tails ? std::make_shared<HostTailPool>(*tails, num_lcm_blocks, slots_per_group) : nullptr),
          control_memory_{tails_ ? SlotShape::Of<TailControl>() : SlotShape::Of<Control>(), 256,
                          std::pmr::new_delete_resource()},
          num_lcm_blocks_{num_lcm_blocks},
          lcm_blocks_(checkedLcmBlockCount(num_lcm_blocks)),
          group_availability_(slots_per_group.size() + (tails_ ? 1 : 0)),
          num_groups_{group_availability_.size()} {
        if (tails_) slots_per_group.push_back(tails_->Config().tail_slots_per_parent);
        for (std::size_t group_id = 0; group_id < slots_per_group.size(); ++group_id) {
            const auto packing = slots_per_group[group_id];
            _assert(packing > 0, "slots_per_parent must be > 0");
            _assert(static_cast<std::int64_t>(num_lcm_blocks) * packing <= std::numeric_limits<std::int32_t>::max(),
                    "group cache page count exceeds int32 range");
            group_availability_[group_id].packing = packing;
            if (packing > kInlineOccupancySlots) {
                // Rounded up without overflowing near the int32 maximum.
                const auto words = packing / kInlineOccupancySlots + (packing % kInlineOccupancySlots != 0 ? 1 : 0);
                wide_occupancy_words_ = std::max(wide_occupancy_words_, static_cast<std::size_t>(words));
            }
        }
        if (tails_) RegisterGroup(tails_->SpillGroupId(), tails_->Config().tail_slots_per_parent, 1);
        // Ids 1..num_lcm_blocks, counted so that INT32_MAX ends the loop.
        for (std::int32_t i = 0; i < num_lcm_blocks; ++i) {
            free_parent_ids_.push_back(i + 1);
        }
    }

    // Non-owning RAII observer notified whenever an LCM parent transitions
    // between empty (unbound) and bound. Detached automatically on destruction
    // of either the observer or the observed BlockPool.
    class ParentLifecycleObserver {
    public:
        using Callback = void (*)(void*, std::int32_t) noexcept;

        ParentLifecycleObserver() noexcept = default;
        ParentLifecycleObserver(const ParentLifecycleObserver&) = delete;
        ParentLifecycleObserver& operator=(const ParentLifecycleObserver&) = delete;
        ParentLifecycleObserver(ParentLifecycleObserver&&) = delete;
        ParentLifecycleObserver& operator=(ParentLifecycleObserver&&) = delete;
        ~ParentLifecycleObserver() noexcept { Detach(); }

        void Attach(BlockPool& pool, Callback on_bound, Callback on_unbound, void* context) noexcept {
            Detach();
            pool_ = &pool;
            on_bound_ = on_bound;
            on_unbound_ = on_unbound;
            context_ = context;
            next_ = pool.parent_observers_;
            if (next_ != nullptr) {
                next_->prev_ = this;
            }
            pool.parent_observers_ = this;
        }

        void Detach() noexcept {
            if (pool_ == nullptr) {
                return;
            }
            if (prev_ != nullptr) {
                prev_->next_ = next_;
            } else {
                pool_->parent_observers_ = next_;
            }
            if (next_ != nullptr) {
                next_->prev_ = prev_;
            }
            pool_ = nullptr;
            prev_ = nullptr;
            next_ = nullptr;
            on_bound_ = nullptr;
            on_unbound_ = nullptr;
            context_ = nullptr;
        }

    private:
        friend class BlockPool;

        BlockPool* pool_{nullptr};
        ParentLifecycleObserver* prev_{nullptr};
        ParentLifecycleObserver* next_{nullptr};
        Callback on_bound_{nullptr};
        Callback on_unbound_{nullptr};
        void* context_{nullptr};
    };

    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;
    ~BlockPool() noexcept {
        while (parent_observers_ != nullptr) {
            parent_observers_->Detach();
        }
        FatalCheck(NumOccupiedSlots() == 0, "BlockPool destroyed with live block references");
    }

    const std::shared_ptr<HostTailPool>& HostTails() const { return tails_; }

    // Default pages a request must reach before graduating from the shared
    // short-tail partial-parent pool to dedicated Request-Affinity allocation.
    static constexpr std::int32_t kDefaultAffinityThresholdPages = 32;

    template <class Visit>
    void VisitBlockSlots(std::uint32_t group_id, CacheBlockLocation location, Visit visit) const {
        visit(group_id, location);
        if (!tails_ || !tails_->Owns(group_id)) return;
        tails_->VisitSpills(ResolveCacheBlockId(group_id, location),
                            [&](CacheBlockLocation spill) { visit(tails_->SpillGroupId(), spill); });
    }

    void EnableSlotGenerations() {
        _assert(NumOccupiedSlots() == 0, "slot generation tracking must be enabled on an empty pool");
        has_host_tracking_ = true;
        if (slot_generations_.empty()) {
            slot_generations_.resize(lcm_blocks_.size());
            free_slot_generation_buffers_.resize(num_groups_);
            for (auto& freelist : free_slot_generation_buffers_) {
                freelist.reserve(kMaxPooledGenerationBuffersPerGroup);
            }
        }
        ensureBindingGenerations();
    }

    std::int32_t NumLcmBlocks() const noexcept { return num_lcm_blocks_; }
    void SetAffinityThresholdPages(std::int32_t threshold) {
        _assert(threshold >= 1, "affinity_threshold_pages must be >= 1");
        affinity_threshold_pages_ = threshold;
    }
    std::int32_t AffinityThresholdPages() const noexcept { return affinity_threshold_pages_; }
    void SetRetractionParentReserve(std::int32_t reserve) {
        _assert(reserve >= 0 && reserve <= num_lcm_blocks_,
                "retraction_parent_reserve must lie in [0, num_lcm_blocks]");
        retraction_parent_reserve_ = reserve;
    }
    std::int32_t RetractionParentReserve() const noexcept { return retraction_parent_reserve_; }
    std::int32_t NumEmptyLcmBlocks() const noexcept { return static_cast<std::int32_t>(free_parent_ids_.size()); }
    // Empty parents available to normal admissions and L2 writebacks (leaving
    // retraction_parent_reserve_ untouched for retraction snapshots).
    [[gnu::always_inline]] std::int32_t NumEffectiveEmptyLcmBlocks() const noexcept {
        const std::int32_t empty = NumEmptyLcmBlocks();
        if (retraction_parent_reserve_ == 0) [[likely]] {
            return empty;
        }
        return empty > retraction_parent_reserve_ ? empty - retraction_parent_reserve_ : 0;
    }
    std::int32_t NumAvailableSlots(std::uint32_t group_id, bool allow_reserved_parents = false) const {
        const std::size_t available = availableBlocks(group_id, allow_reserved_parents);
        _assert(available <= static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()),
                "available slot count exceeds int32 range");
        return static_cast<std::int32_t>(available);
    }
    std::int64_t ParentsNeeded(std::uint32_t group_id, std::span<const std::int64_t> blocks_by_bucket,
                               std::span<const std::int64_t> holes_by_bucket, std::int64_t any_bucket_blocks,
                               std::int64_t spill_holes) const {
        const auto parents =
            ParentsNeededForBuckets(blocks_by_bucket, holes_by_bucket, any_bucket_blocks, Packing(group_id));
        if (!tails_ || !tails_->Owns(group_id)) return parents;
        auto blocks = any_bucket_blocks;
        for (auto count : blocks_by_bucket) blocks += count;
        return parents + tails_->Config().ParentsNeeded(blocks, spill_holes);
    }

    // Unoccupied child slots in parents already bound to this group.
    std::int32_t NumFreeSlots(std::uint32_t group_id) const noexcept {
        return static_cast<std::int32_t>(placement(group_id).FreeSlots());
    }
    // The same holes, per bucket (slot % shard_count). Buckets exist once
    // the group is registered; an unregistered group has none.
    std::span<const std::int64_t> FreeSlotsByBucket(std::uint32_t group_id) const noexcept {
        return placement(group_id).free_slots_by_bucket;
    }

    [[gnu::always_inline]] std::int32_t Packing(std::uint32_t group_id) const {
        const std::int32_t packing = placement(group_id).packing;
        _assert(packing > 0, "group packing must be positive");
        return packing;
    }

    // Minimum occupied slots in a bound parent, or the packing when this
    // group has no bound parent. Full parents need not appear in the hole
    // indexes; every partial parent appears in at least one bucket's order.
    std::int32_t MinimumParentOccupancy(std::uint32_t group_id) const {
        const GroupAvailability& group = placement(group_id);
        std::int32_t minimum = group.packing;
        for (const auto& parents : group.parents_by_bucket) {
            if (!parents.empty()) {
                minimum = std::min(minimum, -parents.rbegin()->first);
            }
        }
        if (dedicated_parent_count_ > 0 && group_id < dedicated_parents_by_bucket_.size()) [[unlikely]] {
            for (const auto& parents : dedicated_parents_by_bucket_[group_id]) {
                if (!parents.empty()) {
                    minimum = std::min(minimum, -parents.rbegin()->first);
                }
            }
        }
        return minimum;
    }

    std::int32_t ResolveCacheBlockId(std::uint32_t group_id, CacheBlockLocation location) const {
        const auto& group = placement(group_id);
        _assert(location.lcm_block_id > 0 && location.lcm_block_id <= num_lcm_blocks_,
                "LCM block id is outside the owning pool");
        const std::int32_t packing = group.packing;
        _assert(location.slot_index >= 0 && location.slot_index < packing, "cache block slot is out of range");
        const std::int64_t id =
            1 + (static_cast<std::int64_t>(location.lcm_block_id) - 1) * packing + location.slot_index;
        _assert(id <= std::numeric_limits<std::int32_t>::max(), "cache block id exceeds int32 range");
        return static_cast<std::int32_t>(id);
    }

    std::optional<CacheBlockLocation> ResolveCacheBlockLocation(std::uint32_t group_id,
                                                                std::int32_t cache_block_id) const {
        if (cache_block_id <= 0) {
            return std::nullopt;
        }
        const std::int32_t packing = Packing(group_id);
        const std::int64_t zero_based = static_cast<std::int64_t>(cache_block_id) - 1;
        const std::int64_t lcm_block_id = zero_based / packing + 1;
        if (lcm_block_id > num_lcm_blocks_) {
            return std::nullopt;
        }
        return CacheBlockLocation{
            .lcm_block_id = static_cast<std::int32_t>(lcm_block_id),
            .slot_index = static_cast<std::int32_t>(zero_based % packing),
        };
    }

    // Fix placement geometry before this group allocates any blocks. Repeated
    // registration is allowed only with the same geometry, including after free.
    void RegisterGroup(std::uint32_t group_id, std::int32_t packing, std::int32_t shard_count) {
        _assert(packing > 0 && shard_count > 0 && packing % shard_count == 0,
                "shard_count must be positive and divide parent packing");
        GroupAvailability& group = placement(group_id);
        _assert(group.packing == packing, "cache group packing changed after construction");
        if (group.parents_by_bucket.empty()) {
            group.parents_by_bucket.resize(static_cast<std::size_t>(shard_count));
            group.free_slots_by_bucket.assign(static_cast<std::size_t>(shard_count), 0);
        } else {
            _assert(group.packing == packing && group.parents_by_bucket.size() == static_cast<std::size_t>(shard_count),
                    "cache group geometry changed after registration");
        }
    }

    CacheBlockRef AcquireBlock(std::uint32_t group_id, bool allow_reserved_parents = false) {
        if (availableBlocks(group_id, allow_reserved_parents) == 0) return {};
        CacheBlockRef block;
        acquireAvailableBlocks(group_id, std::span{&block, 1}, {});
        return block;
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num) {
        return AcquireBlocks(group_id, num, {}, /*allow_reserved_parents=*/false);
    }

    std::vector<CacheBlockRef> AcquireBlocks(std::uint32_t group_id, std::int32_t num,
                                             std::span<const std::int32_t> bucket_loads,
                                             bool allow_reserved_parents = false) {
        if (num <= 0) {
            return {};
        }
        validateBucketLoads(group_id, bucket_loads);
        if (availableBlocks(group_id, allow_reserved_parents) < static_cast<std::size_t>(num)) return {};
        std::vector<CacheBlockRef> blocks(static_cast<std::size_t>(num));
        acquireAvailableBlocks(group_id, blocks, bucket_loads);
        return blocks;
    }

    // Batch Request-Affinity acquisition for packed groups:
    // - Graduated long requests (`open_dedicated = true`): fill their own
    //   `preferred` parent first (requiring matching group and binding
    //   generation), then open a dedicated parent when
    //   `spare_empty_parents > 0`, keeping long requests' pinned blocks out of
    //   other requests' parents so finishing a request frees whole parents.
    // - Short requests (`open_dedicated = false`): pack into non-dedicated
    //   shared partial parents (`tier 0`), opening a new shared parent when
    //   `spare_empty_parents > 0` before touching any dedicated parent's holes.
    // Falls back to `tier 1` holes when `spare_empty_parents == 0` so capacity
    // stays 100% consistent with ShadowOccupancy (zero false OOM).
    [[gnu::noinline]] std::vector<CacheBlockRef> AcquireBlocksWithAffinity(std::uint32_t group_id, std::int32_t count,
                                                                           std::span<const std::int32_t> bucket_loads,
                                                                           AffinityHint& preferred, bool open_dedicated,
                                                                           bool allow_reserved_parents,
                                                                           std::int32_t spare_empty_parents) {
        if (count <= 0) {
            return {};
        }
        if (tails_ != nullptr) {
            return AcquireBlocks(group_id, count, bucket_loads, allow_reserved_parents);
        }
        const auto packing = placement(group_id).packing;
        validateBucketLoads(group_id, bucket_loads);
        if (availableBlocks(group_id, allow_reserved_parents) < static_cast<std::size_t>(count)) {
            return {};
        }
        const bool balanced = bucket_loads.size() > 1;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        ensureBindingGenerations();
        std::vector<std::int64_t> loads;
        if (balanced) {
            loads.assign(bucket_loads.begin(), bucket_loads.end());
        }
        const auto pick_bucket_in_parent = [&](const LcmBlock& parent) -> std::optional<std::int32_t> {
            if (parent.occupied_count >= static_cast<std::uint32_t>(parent.slots)) {
                return std::nullopt;
            }
            if (parent.slots == 1) {
                return 0;
            }
            std::optional<std::pair<std::int64_t, std::size_t>> best;
            std::int32_t best_slot = -1;
            for (std::size_t b = 0; b < group.parents_by_bucket.size(); ++b) {
                if (parent.first_free_slots[b] < packing) {
                    const std::pair<std::int64_t, std::size_t> prio{balanced ? loads[b] : 0, b};
                    if (!best || prio < *best) {
                        best = prio;
                        best_slot = parent.first_free_slots[b];
                    }
                }
            }
            if (!best) {
                return std::nullopt;
            }
            return best_slot;
        };

        std::vector<CacheBlockRef> out;
        out.reserve(static_cast<std::size_t>(count));
        {
            AvailabilityBatch batch{*this, group};
            for (std::int32_t i = 0; i < count; ++i) {
                CacheBlockLocation location;
                bool mark_dedicated = false;
                bool placed = false;
                bool newly_opened = false;

                // 1. Try existing preferred parent first (zero extra parent cost).
                if (preferred.parent_id > 0 && static_cast<std::size_t>(preferred.parent_id) <= lcm_blocks_.size()) {
                    const LcmBlock& pref = lcmBlock(preferred.parent_id);
                    if (pref.bound_group == group_id &&
                        binding_generations_[static_cast<std::size_t>(preferred.parent_id - 1)] ==
                            preferred.binding_generation) {
                        if (const auto slot = pick_bucket_in_parent(pref)) {
                            location = CacheBlockLocation{preferred.parent_id, *slot};
                            mark_dedicated = pref.dedicated_affinity;
                            placed = true;
                        }
                    } else {
                        preferred = {};
                    }
                }

                // 2. Graduated long request with spare empty parent: open a fresh dedicated parent.
                if (!placed && open_dedicated && spare_empty_parents > 0 &&
                    effectiveEmptyParents(allow_reserved_parents) > 0) {
                    const std::int32_t slot =
                        balanced ? static_cast<std::int32_t>(std::ranges::min_element(loads) - loads.begin()) : 0;
                    location = CacheBlockLocation{free_parent_ids_.front(), slot};
                    mark_dedicated = true;
                    newly_opened = true;
                    --spare_empty_parents;
                    placed = true;
                }

                // 3. Fallback to standard placement (tier-0 shared holes first; avoid tier-1
                //    dedicated parents if spare_empty_parents > 0).
                if (!placed) {
                    const bool avoid_dedicated =
                        spare_empty_parents > 0 && effectiveEmptyParents(allow_reserved_parents) > 0;
                    location = nextLocation(
                        group_id, group, loads, batch.Pending(),
                        avoid_dedicated ? DedicatedFallback::kOnlyWhenNoEmpty : DedicatedFallback::kBeforeEmpty);
                    newly_opened = lcmBlock(location.lcm_block_id).occupied_count == 0;
                    if (newly_opened) {
                        if (spare_empty_parents > 0) {
                            --spare_empty_parents;
                        }
                        if (open_dedicated) {
                            mark_dedicated = true;
                        }
                    }
                }

                out.push_back(createAffinityBlockRef(group_id, packing, location, batch, mark_dedicated));
                if (newly_opened && mark_dedicated) {
                    preferred = AffinityHint{location.lcm_block_id,
                                             binding_generations_[static_cast<std::size_t>(location.lcm_block_id - 1)]};
                }
                if (balanced) {
                    ++loads[static_cast<std::size_t>(location.slot_index) % loads.size()];
                }
            }
        }
        return out;
    }

    // Retraction and restore must preserve each block's shard (slot % shard_count)
    // in input order on every rank. Insufficient capacity leaves placement unchanged.
    std::vector<CacheBlockRef> AcquireBlocksInBuckets(std::uint32_t group_id, std::span<const std::int32_t> buckets,
                                                      bool allow_reserved_parents = false) {
        if (buckets.empty()) {
            return {};
        }
        const auto packing = placement(group_id).packing;
        GroupAvailability& group = prepareAvailability(group_id, packing);
        std::vector<std::int64_t> blocks_by_bucket(group.parents_by_bucket.size(), 0);
        for (const std::int32_t bucket : buckets) {
            _assert(bucket >= 0 && static_cast<std::size_t>(bucket) < blocks_by_bucket.size(),
                    "requested bucket is outside the registered shard count");
            ++blocks_by_bucket[static_cast<std::size_t>(bucket)];
        }
        const auto spill_holes = tails_ ? NumFreeSlots(tails_->SpillGroupId()) : 0;
        if (ParentsNeeded(group_id, blocks_by_bucket, group.free_slots_by_bucket, 0, spill_holes) >
            effectiveEmptyParents(allow_reserved_parents))
            return {};
        std::vector<CacheBlockRef> blocks(buckets.size());
        acquirePlacedBlocks(group_id, blocks, [&](std::size_t i, std::int32_t pending) {
            return nextLocationInBucket(group_id, group, static_cast<std::size_t>(buckets[i]), pending);
        });
        return blocks;
    }

    // One block at a given free child slot of a parent already bound to this
    // group. The one placement that names its slot: a lone request's
    // compaction (LoneRequestAdmission::Compact) moves a block into a
    // hole of one of the request's own denser parents.
    CacheBlockRef AcquireBlockAt(std::uint32_t group_id, CacheBlockLocation location) {
        const LcmBlock& parent = lcmBlock(location.lcm_block_id);
        _assert(parent.IsBound() && parent.bound_group == group_id && location.slot_index >= 0 &&
                    location.slot_index < parent.slots &&
                    !parent.SlotOccupied(static_cast<std::size_t>(location.slot_index)),
                "a placed block takes a free slot of a parent bound to its group");
        if (tails_ && tails_->Owns(group_id) && NumAvailableSlots(group_id) == 0) return {};
        CacheBlockRef block;
        acquirePlacedBlocks(group_id, std::span{&block, 1}, [location](std::size_t, std::int32_t) { return location; });
        return block;
    }

    std::vector<CacheBlockRef> AcquireUpToBlocks(std::uint32_t group_id, std::int32_t max_num,
                                                 bool allow_reserved_parents = false) {
        if (max_num <= 0) {
            return {};
        }
        const auto take =
            std::min(static_cast<std::size_t>(max_num), availableBlocks(group_id, allow_reserved_parents));
        if (take == 0) return {};
        std::vector<CacheBlockRef> blocks(take);
        acquireAvailableBlocks(group_id, blocks, {});
        return blocks;
    }

    bool IsParentBound(std::int32_t lcm_block_id) const { return lcmBlock(lcm_block_id).IsBound(); }
    std::optional<std::uint32_t> BoundGroup(std::int32_t lcm_block_id) const {
        const LcmBlock& parent = lcmBlock(lcm_block_id);
        return parent.IsBound() ? std::optional<std::uint32_t>{parent.bound_group} : std::nullopt;
    }
    std::uint64_t BindingGeneration(std::int32_t lcm_block_id) const {
        _assert(lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) <= lcm_blocks_.size(),
                "LCM block id out of range");
        if (binding_generations_.empty()) {
            return 0;
        }
        return binding_generations_[static_cast<std::size_t>(lcm_block_id - 1)];
    }
    bool IsDedicatedAffinity(std::int32_t lcm_block_id) const { return lcmBlock(lcm_block_id).dedicated_affinity; }
    // AffinityHint of the last block in `blocks` owned by this pool residing in
    // a dedicated Request-Affinity parent, or {} if none.
    AffinityHint LatestDedicatedAffinity(std::span<const CacheBlockRef> blocks) const {
        for (auto it = blocks.rbegin(); it != blocks.rend(); ++it) {
            if (*it && it->IsOwnedBy(*this)) {
                const std::int32_t lcm_id = (*it)->Location().lcm_block_id;
                if (IsDedicatedAffinity(lcm_id)) {
                    return AffinityHint{.parent_id = lcm_id, .binding_generation = BindingGeneration(lcm_id)};
                }
            }
        }
        return {};
    }
    std::int32_t OccupiedCount(std::int32_t lcm_block_id) const {
        return static_cast<std::int32_t>(lcmBlock(lcm_block_id).occupied_count);
    }
    bool IsOccupied(CacheBlockLocation location) const {
        const LcmBlock& lcm_block = lcmBlock(location.lcm_block_id);
        return location.slot_index >= 0 && location.slot_index < lcm_block.slots &&
               lcm_block.SlotOccupied(static_cast<std::size_t>(location.slot_index));
    }
    // Visits every occupied LCM parent once as (lcm_block_id, group_id, occupied_count).
    template <class Visit>
    void ForEachOccupiedParent(Visit&& visit) const {
        const LcmBlock* const blocks = lcm_blocks_.data();
        const std::int32_t count = num_lcm_blocks_;
        for (std::int32_t i = 0; i < count; ++i) {
            const std::uint32_t occupied = blocks[i].occupied_count;
            if (occupied == 0) {
                continue;
            }
            _assert(blocks[i].IsBound(), "occupied LCM parent has a bound group");
            visit(i + 1, blocks[i].bound_group, static_cast<std::int32_t>(occupied));
        }
    }
    // Visits occupied slot indices in `lcm_block_id` in ascending order,
    // stopping early if `visit(slot_index)` returns false.
    template <class Visit>
    void ForEachOccupiedSlot(std::int32_t lcm_block_id, Visit&& visit) const {
        const LcmBlock& parent = lcmBlock(lcm_block_id);
        if (parent.occupied_count == 0) {
            return;
        }
        if (parent.slots <= kInlineOccupancySlots) {
            std::uint64_t bits = parent.occupancy;
            while (bits != 0) {
                const auto slot = static_cast<std::int32_t>(std::countr_zero(bits));
                if (!visit(slot)) {
                    return;
                }
                bits &= bits - 1;
            }
            return;
        }
        const std::size_t num_words =
            CeilDiv(static_cast<std::size_t>(parent.slots), static_cast<std::size_t>(kInlineOccupancySlots));
        const std::uint64_t* const words = parent.wide_occupancy.get();
        _assert(words != nullptr, "wide LCM parent missing occupancy words");
        for (std::size_t w = 0; w < num_words; ++w) {
            std::uint64_t bits = words[w];
            const std::int32_t base = static_cast<std::int32_t>(w * kInlineOccupancySlots);
            while (bits != 0) {
                const auto slot = base + static_cast<std::int32_t>(std::countr_zero(bits));
                if (!visit(slot)) {
                    return;
                }
                bits &= bits - 1;
            }
        }
    }
    std::uint64_t OccupiedGeneration(CacheBlockLocation location) const {
        if (slot_generations_.empty() || location.lcm_block_id <= 0 || location.lcm_block_id > num_lcm_blocks_) {
            return 0;
        }
        const LcmBlock& lcm_block = lcmBlock(location.lcm_block_id);
        if (location.slot_index < 0 || location.slot_index >= lcm_block.slots ||
            !lcm_block.SlotOccupied(static_cast<std::size_t>(location.slot_index))) {
            return 0;
        }
        const auto& gens = slot_generations_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        return gens != nullptr ? gens[static_cast<std::size_t>(location.slot_index)] : 0;
    }
    std::int64_t NumOccupiedSlots() const noexcept {
        std::int64_t count = 0;
        for (const LcmBlock& block : lcm_blocks_) {
            count += static_cast<std::int64_t>(block.occupied_count);
        }
        return count;
    }
    // Only primary blocks have independent references in the prefix or storage index.
    std::int64_t NumOccupiedBlocks() const {
        return NumOccupiedSlots() - (tails_ ? static_cast<std::int64_t>(tails_->Occupied()) : 0);
    }
    std::vector<CacheBlockLocation> OccupiedLocations(std::int32_t lcm_block_id) const {
        const LcmBlock& lcm_block = lcmBlock(lcm_block_id);
        std::vector<CacheBlockLocation> locations;
        locations.reserve(lcm_block.occupied_count);
        for (std::int32_t slot = 0; slot < lcm_block.slots; ++slot) {
            if (lcm_block.SlotOccupied(static_cast<std::size_t>(slot))) {
                locations.push_back(CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = slot});
            }
        }
        return locations;
    }

    // A hint for a later Release(location): prefetches its LCM parent's
    // record, found by its ID alone. Parent records live as long as the pool.
    void PrefetchRelease(CacheBlockLocation location) const noexcept {
        if (location.lcm_block_id > 0 && location.lcm_block_id <= num_lcm_blocks_) [[likely]] {
            PrefetchObject(lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)]);
        }
    }

    void Release(CacheBlockLocation location) noexcept {
        if (has_host_tracking_) [[unlikely]] {
            releaseWithHostTracking(location);
            return;
        }
        releaseImpl<false>(location);
    }

private:
    friend struct BlockPoolTestAccess;
    enum class DedicatedFallback : std::uint8_t { kBeforeEmpty, kOnlyWhenNoEmpty };
    static constexpr std::int32_t kInlineOccupancySlots = 64;
    static constexpr std::uint32_t kUnboundGroup = std::numeric_limits<std::uint32_t>::max();
    using ParentOrder = std::pair<std::int32_t, std::int32_t>;  // -occupancy, parent ID
    struct GroupAvailability {
        std::int32_t packing{0};
        ReleaseCounts released;
        // Holes in bound parents, per bucket (slot % shard_count); empty
        // parents remain pool-wide. The group total is derived from this, so
        // the two cannot disagree.
        std::vector<std::int64_t> free_slots_by_bucket;
        // Shared partial parents (tier 0), indexed by bucket.
        std::vector<std::set<ParentOrder>> parents_by_bucket;

        std::size_t FreeSlots() const noexcept {
            std::int64_t total = 0;
            for (const std::int64_t holes : free_slots_by_bucket) {
                total += holes;
            }
            return static_cast<std::size_t>(total);
        }
    };
    static_assert(sizeof(GroupAvailability) == 72, "keep GroupAvailability compact");
    struct LcmBlock {
        std::uint32_t bound_group{kUnboundGroup};
        // Opened for a graduated long request's Request-Affinity allocation.
        bool dedicated_affinity{false};
        std::uint32_t occupied_count{0};
        // The bound group's packing; 0 while the parent is empty.
        std::int32_t slots{0};
        // Bit s is set while child slot s is occupied, so an empty parent's
        // bits are all clear. Up to 64 slots they live in the parent itself:
        // the occupancy bits need no other memory. A wider parent uses
        // wide_occupancy instead, allocated at its first wide binding with a
        // word per 64 slots of the pool's widest packing and kept until the
        // pool is destroyed.
        std::uint64_t occupancy{0};
        std::unique_ptr<std::uint64_t[]> wide_occupancy;
        // Only the lowest free slot per bucket is needed, not a list of all holes.
        // The packing is the sentinel for a bucket with no free slot.
        std::vector<std::int32_t> first_free_slots;

        bool IsBound() const noexcept { return bound_group != kUnboundGroup; }
        bool SlotOccupied(std::size_t slot) const noexcept {
            const std::uint64_t word =
                slots <= kInlineOccupancySlots ? occupancy : wide_occupancy[slot / kInlineOccupancySlots];
            return ((word >> (slot % kInlineOccupancySlots)) & 1U) != 0;
        }
        void SetSlotOccupied(std::size_t slot, bool occupied) noexcept {
            std::uint64_t& word =
                slots <= kInlineOccupancySlots ? occupancy : wide_occupancy[slot / kInlineOccupancySlots];
            const std::uint64_t bit = std::uint64_t{1} << (slot % kInlineOccupancySlots);
            word = occupied ? (word | bit) : (word & ~bit);
        }
    };
    static_assert(sizeof(LcmBlock) == 56, "keep LcmBlock within one cache line");

    const GroupAvailability& placement(std::uint32_t group_id) const noexcept {
        FatalCheck(group_id < num_groups_, "group id has no placement in this pool");
        return group_availability_[group_id];
    }
    GroupAvailability& placement(std::uint32_t group_id) noexcept {
        FatalCheck(group_id < num_groups_, "group id has no placement in this pool");
        return group_availability_[group_id];
    }

    [[gnu::always_inline]] std::int32_t effectiveEmptyParents(bool allow_reserved_parents) const noexcept {
        return allow_reserved_parents ? NumEmptyLcmBlocks() : NumEffectiveEmptyLcmBlocks();
    }

    std::size_t availableBlocks(std::uint32_t group_id, bool allow_reserved_parents = false) const {
        const auto& group = placement(group_id);
        const std::int32_t empty = effectiveEmptyParents(allow_reserved_parents);
        const auto slots =
            group.FreeSlots() + static_cast<std::size_t>(empty) * static_cast<std::size_t>(group.packing);
        if (!tails_ || !tails_->Owns(group_id)) return slots;
        const std::int64_t holes[] = {NumFreeSlots(group_id)};
        const auto spill_holes = NumFreeSlots(tails_->SpillGroupId());
        constexpr std::int64_t no_fixed_blocks[] = {0};
        std::int64_t low = 0;
        std::int64_t high = static_cast<std::int64_t>(slots);
        while (low < high) {
            const auto count = low + (high - low + 1) / 2;
            if (ParentsNeeded(group_id, no_fixed_blocks, holes, count, spill_holes) <= empty)
                low = count;
            else
                high = count - 1;
        }
        return static_cast<std::size_t>(low);
    }

    [[gnu::cold, gnu::noinline]] std::vector<std::set<ParentOrder>>& dedicatedBuckets(std::uint32_t group_id) noexcept {
        return dedicated_parents_by_bucket_[group_id];
    }

    static void removeAvailability(std::vector<std::set<ParentOrder>>& by_bucket, std::int32_t packing,
                                   const LcmBlock& parent, std::int32_t id) {
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        for (std::size_t bucket = 0; bucket < by_bucket.size(); ++bucket) {
            if (parent.first_free_slots[bucket] < packing) {
                const auto erased = by_bucket[bucket].erase({-static_cast<std::int32_t>(parent.occupied_count), id});
                FatalCheck(erased == 1, "partial LCM parent missing from its bucket index");
            }
        }
    }

    static void addAvailability(std::vector<std::set<ParentOrder>>& by_bucket, std::int32_t packing,
                                const LcmBlock& parent, std::int32_t id) {
        if (parent.occupied_count == static_cast<std::uint32_t>(parent.slots)) {
            return;
        }
        for (std::size_t bucket = 0; bucket < by_bucket.size(); ++bucket) {
            if (parent.first_free_slots[bucket] < packing) {
                const auto [_, inserted] =
                    by_bucket[bucket].emplace(-static_cast<std::int32_t>(parent.occupied_count), id);
                FatalCheck(inserted, "partial LCM parent already present in its bucket index");
            }
        }
    }

    [[gnu::always_inline]] GroupAvailability& prepareAvailability(std::uint32_t group_id, std::int32_t packing) {
        _assert(placement(group_id).packing == packing, "cache group packing changed after construction");
        if (placement(group_id).parents_by_bucket.empty()) [[unlikely]] {
            RegisterGroup(group_id, packing, 1);
        }
        return placement(group_id);
    }

    // Keeps one partially modified parent out of parents_by_bucket across
    // consecutive placements in a batch, flushing via RAII on completion or
    // exception so bucket indices always remain consistent.
    class AvailabilityBatch {
    public:
        AvailabilityBatch(BlockPool& pool, GroupAvailability& group) noexcept : pool_{pool}, group_{group} {}
        AvailabilityBatch(const AvailabilityBatch&) = delete;
        AvailabilityBatch& operator=(const AvailabilityBatch&) = delete;
        ~AvailabilityBatch() noexcept { flush(); }

        std::int32_t Pending() const noexcept { return pending_parent_id_; }

        void PrepareForOccupy(std::int32_t lcm_block_id) noexcept {
            if (lcm_block_id == pending_parent_id_) {
                return;
            }
            flush();
            LcmBlock& parent = pool_.lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)];
            if (parent.occupied_count > 0) {
                auto& by_bucket =
                    parent.dedicated_affinity ? pool_.dedicatedBuckets(parent.bound_group) : group_.parents_by_bucket;
                removeAvailability(by_bucket, group_.packing, parent, lcm_block_id);
            }
            pending_parent_id_ = lcm_block_id;
        }

    private:
        void flush() noexcept {
            if (pending_parent_id_ != 0) {
                const LcmBlock& parent = pool_.lcm_blocks_[static_cast<std::size_t>(pending_parent_id_ - 1)];
                auto& by_bucket =
                    parent.dedicated_affinity ? pool_.dedicatedBuckets(parent.bound_group) : group_.parents_by_bucket;
                addAvailability(by_bucket, group_.packing, parent, pending_parent_id_);
                pending_parent_id_ = 0;
            }
        }

        BlockPool& pool_;
        GroupAvailability& group_;
        std::int32_t pending_parent_id_{0};
    };

    const LcmBlock* partialPending(std::int32_t pending_parent_id) const noexcept {
        if (pending_parent_id == 0) {
            return nullptr;
        }
        const LcmBlock& pending = lcmBlock(pending_parent_id);
        return pending.occupied_count < static_cast<std::uint32_t>(pending.slots) ? &pending : nullptr;
    }

    void validateBucketLoads(std::uint32_t group_id, std::span<const std::int32_t> bucket_loads) const {
        if (bucket_loads.size() <= 1) {
            return;
        }
        _assert(placement(group_id).parents_by_bucket.size() == bucket_loads.size(),
                "allocation loads must match the registered shard_count");
        for (const std::int32_t load : bucket_loads) {
            _assert(load >= 0, "allocation bucket loads must be non-negative");
        }
    }

    std::optional<CacheBlockLocation> bestLocationInTier(const std::vector<std::set<ParentOrder>>& by_bucket,
                                                         std::int32_t packing, std::span<const std::int64_t> loads,
                                                         const LcmBlock* pending,
                                                         std::int32_t pending_parent_id) const {
        using Priority = std::tuple<std::int64_t, std::size_t, std::int32_t, std::int32_t, std::int32_t>;
        std::optional<Priority> best;
        CacheBlockLocation location;
        const auto consider = [&](std::size_t bucket, std::int32_t occupied, std::int32_t id, std::int32_t slot) {
            const Priority priority{loads.empty() ? 0 : loads[bucket], loads.empty() ? 0 : bucket, occupied, id, slot};
            if (!best || priority < *best) {
                best = priority;
                location = CacheBlockLocation{id, slot};
            }
        };
        for (std::size_t bucket = 0; bucket < by_bucket.size(); ++bucket) {
            if (!by_bucket[bucket].empty()) {
                const auto [occupied, id] = *by_bucket[bucket].begin();
                consider(bucket, occupied, id, lcmBlock(id).first_free_slots[bucket]);
            }
            if (pending != nullptr && pending->first_free_slots[bucket] < packing) {
                consider(bucket, -static_cast<std::int32_t>(pending->occupied_count), pending_parent_id,
                         pending->first_free_slots[bucket]);
            }
        }
        return best ? std::optional<CacheBlockLocation>{location} : std::nullopt;
    }

    std::optional<CacheBlockLocation> bestLocationInTierBucket(const std::set<ParentOrder>& parents,
                                                               std::int32_t packing, std::size_t bucket,
                                                               const LcmBlock* pending,
                                                               std::int32_t pending_parent_id) const {
        std::optional<ParentOrder> best;
        std::int32_t slot = 0;
        if (!parents.empty()) {
            best = *parents.begin();
            slot = lcmBlock(best->second).first_free_slots[bucket];
        }
        if (pending != nullptr && pending->first_free_slots[bucket] < packing) {
            const ParentOrder candidate{-static_cast<std::int32_t>(pending->occupied_count), pending_parent_id};
            if (!best || candidate < *best) {
                best = candidate;
                slot = pending->first_free_slots[bucket];
            }
        }
        return best ? std::optional<CacheBlockLocation>{CacheBlockLocation{best->second, slot}} : std::nullopt;
    }

    [[gnu::cold, gnu::noinline]] std::optional<CacheBlockLocation> nextDedicatedLocation(
        std::uint32_t group_id, const GroupAvailability& group, std::span<const std::int64_t> loads,
        const LcmBlock* pending, std::int32_t pending_parent_id) const {
        if (group_id >= dedicated_parents_by_bucket_.size() || dedicated_parents_by_bucket_[group_id].empty()) {
            return std::nullopt;
        }
        const LcmBlock* dedicated_pending = (pending != nullptr && pending->dedicated_affinity) ? pending : nullptr;
        return bestLocationInTier(dedicated_parents_by_bucket_[group_id], group.packing, loads, dedicated_pending,
                                  pending_parent_id);
    }

    [[gnu::cold, gnu::noinline]] std::optional<CacheBlockLocation> nextDedicatedLocationInBucket(
        std::uint32_t group_id, const GroupAvailability& group, std::size_t bucket, const LcmBlock* pending,
        std::int32_t pending_parent_id) const {
        if (group_id >= dedicated_parents_by_bucket_.size() || dedicated_parents_by_bucket_[group_id].empty()) {
            return std::nullopt;
        }
        const LcmBlock* dedicated_pending = (pending != nullptr && pending->dedicated_affinity) ? pending : nullptr;
        return bestLocationInTierBucket(dedicated_parents_by_bucket_[group_id][bucket], group.packing, bucket,
                                        dedicated_pending, pending_parent_id);
    }

    [[gnu::always_inline]] CacheBlockLocation nextLocation(std::uint32_t group_id, const GroupAvailability& group,
                                                           std::span<const std::int64_t> loads,
                                                           std::int32_t pending_parent_id,
                                                           DedicatedFallback dedicated_fallback) const {
        // Ordinary allocation orders by parent occupancy, parent ID, then slot.
        // Balanced allocation puts request load and bucket ID before that order.
        // Shared partial parents (tier 0) are always preferred over dedicated
        // Request-Affinity parents (tier 1).
        const LcmBlock* pending = partialPending(pending_parent_id);
        const LcmBlock* shared_pending = (pending != nullptr && !pending->dedicated_affinity) ? pending : nullptr;
        if (const auto shared =
                bestLocationInTier(group.parents_by_bucket, group.packing, loads, shared_pending, pending_parent_id)) {
            return *shared;
        }
        if (dedicated_parent_count_ > 0 &&
            (dedicated_fallback == DedicatedFallback::kBeforeEmpty || free_parent_ids_.empty())) [[unlikely]] {
            if (const auto dedicated = nextDedicatedLocation(group_id, group, loads, pending, pending_parent_id)) {
                return *dedicated;
            }
        }
        // Every hole in bound parents is exhausted before opening a FIFO parent.
        FatalCheck(!free_parent_ids_.empty(), "prechecked block capacity was exhausted");
        const auto slot =
            loads.empty() ? 0 : static_cast<std::int32_t>(std::ranges::min_element(loads) - loads.begin());
        return CacheBlockLocation{free_parent_ids_.front(), slot};
    }

    // Placement confined to one bucket: the bucket's own partial-parent
    // index head (tier 0 before tier 1), else the FIFO's next empty parent at
    // the bucket's slot.
    CacheBlockLocation nextLocationInBucket(std::uint32_t group_id, const GroupAvailability& group, std::size_t bucket,
                                            std::int32_t pending_parent_id) const {
        const LcmBlock* pending = partialPending(pending_parent_id);
        const LcmBlock* shared_pending = (pending != nullptr && !pending->dedicated_affinity) ? pending : nullptr;
        if (const auto shared = bestLocationInTierBucket(group.parents_by_bucket[bucket], group.packing, bucket,
                                                         shared_pending, pending_parent_id)) {
            return *shared;
        }
        if (dedicated_parent_count_ > 0) [[unlikely]] {
            if (const auto dedicated =
                    nextDedicatedLocationInBucket(group_id, group, bucket, pending, pending_parent_id)) {
                return *dedicated;
            }
        }
        FatalCheck(!free_parent_ids_.empty(), "prechecked bucket capacity was exhausted");
        return CacheBlockLocation{free_parent_ids_.front(), static_cast<std::int32_t>(bucket)};
    }

    void acquireAvailableBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks,
                                std::span<const std::int32_t> bucket_loads) {
        const bool balanced = bucket_loads.size() > 1;
        GroupAvailability& group = prepareAvailability(group_id, placement(group_id).packing);
        std::vector<std::int64_t> loads;
        if (balanced) {
            loads.assign(bucket_loads.begin(), bucket_loads.end());
        }
        acquirePlacedBlocks(group_id, blocks, [&](std::size_t, std::int32_t pending) {
            const auto location = nextLocation(group_id, group, loads, pending, DedicatedFallback::kBeforeEmpty);
            if (balanced) ++loads[static_cast<std::size_t>(location.slot_index) % loads.size()];
            return location;
        });
    }

    // Flush this group's indexes before another group can take the remaining parents.
    template <class NextLocation>
    void placeBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks, NextLocation next_location) {
        auto& group = placement(group_id);
        AvailabilityBatch batch{*this, group};
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            const auto location = next_location(i, batch.Pending());
            blocks[i] = createBlockRef(group_id, group.packing, location, batch);
        }
    }

    template <class NextLocation>
    void acquirePlacedBlocks(std::uint32_t group_id, std::span<CacheBlockRef> blocks, NextLocation next_location) {
        placeBlocks(group_id, blocks, next_location);
        if (tails_ && tails_->Owns(group_id)) reserveSpills(group_id, blocks);
    }

    static std::size_t checkedLcmBlockCount(std::int32_t num_lcm_blocks) {
        _assert(num_lcm_blocks >= 0, "num_lcm_blocks must be >= 0");
        return static_cast<std::size_t>(num_lcm_blocks);
    }

    [[gnu::always_inline]] const LcmBlock& lcmBlock(std::int32_t lcm_block_id) const {
        _assert(lcm_block_id > 0 && lcm_block_id <= num_lcm_blocks_, "LCM block id out of range");
        return lcm_blocks_[static_cast<std::size_t>(lcm_block_id - 1)];
    }

    CacheBlockRef createBlockRef(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location,
                                 AvailabilityBatch& batch) {
        if (slots_per_parent > kInlineOccupancySlots) [[unlikely]] {
            LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
            if (parent.wide_occupancy == nullptr) {
                allocateWideOccupancy(parent, wide_occupancy_words_);
            }
        }
        auto* control = allocateBlockControl(location);
        // A CacheBlockRef releases its slot on destruction, so occupy it before constructing the ref.
        batch.PrepareForOccupy(location.lcm_block_id);
        occupy(group_id, slots_per_parent, location);
        if (!slot_generations_.empty()) [[unlikely]] {
            recordSlotGeneration(group_id, location, slots_per_parent, control->object().Generation());
        }
        return CacheBlockRef{*control};
    }

    CacheBlockRef createAffinityBlockRef(std::uint32_t group_id, std::int32_t slots_per_parent,
                                         CacheBlockLocation location, AvailabilityBatch& batch, bool mark_dedicated) {
        LcmBlock& parent = lcm_blocks_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        const bool opening_dedicated = mark_dedicated && parent.occupied_count == 0;
        if (opening_dedicated) {
            ensureDedicatedBuckets(group_id, placement(group_id).parents_by_bucket.size());
        }
        CacheBlockRef ref = createBlockRef(group_id, slots_per_parent, location, batch);
        if (opening_dedicated) {
            parent.dedicated_affinity = true;
            ++dedicated_parent_count_;
        }
        return ref;
    }

    // Out of line so cold allocations stay out of the inlined acquire loops.
    [[gnu::cold, gnu::noinline]] static void allocateWideOccupancy(LcmBlock& parent, std::size_t words) {
        parent.wide_occupancy = std::make_unique<std::uint64_t[]>(words);
    }

    [[gnu::cold, gnu::noinline]] void ensureDedicatedBuckets(std::uint32_t group_id, std::size_t bucket_count) {
        has_host_tracking_ = true;
        if (dedicated_parents_by_bucket_.size() < group_availability_.size()) {
            dedicated_parents_by_bucket_.resize(group_availability_.size());
        }
        if (dedicated_parents_by_bucket_[group_id].empty()) {
            dedicated_parents_by_bucket_[group_id].resize(bucket_count);
        }
    }

    template <bool HostTracking>
    [[gnu::always_inline]] void releaseImpl(CacheBlockLocation location) noexcept {
        FatalCheck(location.lcm_block_id > 0 && location.lcm_block_id <= num_lcm_blocks_,
                   "CacheBlock location has invalid LCM block id");
        const std::size_t parent_idx = static_cast<std::size_t>(location.lcm_block_id - 1);
        LcmBlock& parent = lcm_blocks_[parent_idx];
        FatalCheck(location.slot_index >= 0 && location.slot_index < parent.slots,
                   "CacheBlock location has invalid slot");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        FatalCheck(parent.SlotOccupied(slot) && parent.occupied_count > 0, "CacheBlock location is not occupied");
        FatalCheck(parent.IsBound(), "occupied LCM parent has no bound group");
        const std::uint32_t group_id = parent.bound_group;
        GroupAvailability& group = placement(group_id);
        auto& by_bucket = [&]() -> std::vector<std::set<ParentOrder>>& {
            if constexpr (HostTracking) {
                if (parent.dedicated_affinity) {
                    return dedicated_parents_by_bucket_[group_id];
                }
            }
            return group.parents_by_bucket;
        }();
        removeAvailability(by_bucket, group.packing, parent, location.lcm_block_id);
        parent.SetSlotOccupied(slot, false);
        if constexpr (HostTracking) {
            if (!slot_generations_.empty()) {
                if (auto& gens = slot_generations_[parent_idx]; gens != nullptr) {
                    gens[slot] = 0;
                }
            }
        }
        --parent.occupied_count;
        ++group.released.child_slots;
        const std::size_t buckets = group.parents_by_bucket.size();
        ++group.free_slots_by_bucket[slot % buckets];
        if (parent.occupied_count == 0) {
            ++group.released.parents;
            // An unbound parent's slots leave the group: they belong to the
            // pool-wide empty FIFO again.
            const auto per_bucket = static_cast<std::int64_t>(static_cast<std::size_t>(parent.slots) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                FatalCheck(holes >= per_bucket, "group free-slot count underflow on unbind");
                holes -= per_bucket;
            }
            if constexpr (HostTracking) {
                if (!slot_generations_.empty()) {
                    if (auto& gens = slot_generations_[parent_idx]; gens != nullptr) {
                        FatalCheck(active_slot_generation_buffers_ > 0,
                                   "active slot generation buffer count underflow");
                        --active_slot_generation_buffers_;
                        auto& freelist = free_slot_generation_buffers_[group_id];
                        if (freelist.size() < kMaxPooledGenerationBuffersPerGroup) {
                            freelist.push_back(std::move(gens));
                        } else {
                            gens.reset();
                        }
                    }
                }
                if (parent.dedicated_affinity) {
                    parent.dedicated_affinity = false;
                    FatalCheck(dedicated_parent_count_ > 0, "dedicated parent count underflow");
                    --dedicated_parent_count_;
                }
            }
            parent.bound_group = kUnboundGroup;
            parent.slots = 0;  // its occupancy bits are all clear again
            parent.first_free_slots.clear();
            FatalCheck(free_parent_ids_.size() < static_cast<std::size_t>(num_lcm_blocks_), "LCM free queue overflow");
            free_parent_ids_.push_back(location.lcm_block_id);
            if (parent_observers_ != nullptr) {
                notifyParentUnbound(location.lcm_block_id);
            }
        } else {
            auto& first = parent.first_free_slots[slot % buckets];
            first = std::min(first, location.slot_index);
            addAvailability(by_bucket, group.packing, parent, location.lcm_block_id);
        }
    }

    [[gnu::cold, gnu::noinline]] void releaseWithHostTracking(CacheBlockLocation location) noexcept {
        releaseImpl<true>(location);
    }

    [[gnu::cold, gnu::noinline]] void recordSlotGeneration(std::uint32_t group_id, CacheBlockLocation location,
                                                           std::int32_t slots_per_parent, std::uint64_t generation) {
        auto& gens = slot_generations_[static_cast<std::size_t>(location.lcm_block_id - 1)];
        if (gens == nullptr) {
            auto& freelist = free_slot_generation_buffers_[group_id];
            if (!freelist.empty()) {
                gens = std::move(freelist.back());
                freelist.pop_back();
            } else {
                gens = std::make_unique<std::uint64_t[]>(static_cast<std::size_t>(slots_per_parent));
            }
            ++active_slot_generation_buffers_;
        }
        gens[static_cast<std::size_t>(location.slot_index)] = generation;
    }

    [[gnu::cold, gnu::noinline]] void recordBindingGeneration(std::size_t parent_index) noexcept {
        binding_generations_[parent_index] = ++next_binding_generation_;
    }

    void ensureBindingGenerations() {
        if (binding_generations_.empty()) {
            binding_generations_.assign(lcm_blocks_.size(), 0);
        }
    }

    void occupy(std::uint32_t group_id, std::int32_t slots_per_parent, CacheBlockLocation location) noexcept {
        const std::size_t parent_idx = static_cast<std::size_t>(location.lcm_block_id - 1);
        LcmBlock& parent = lcm_blocks_[parent_idx];
        GroupAvailability& group = placement(group_id);
        const std::size_t buckets = group.parents_by_bucket.size();
        const bool newly_bound = parent.occupied_count == 0;
        if (newly_bound) {
            FatalCheck(!free_parent_ids_.empty() && free_parent_ids_.front() == location.lcm_block_id,
                       "empty LCM placement must consume the next free parent");
            FatalCheck(parent.slots == 0 && parent.occupancy == 0, "empty LCM parent must not retain child slots");
            FatalCheck(buckets > 0, "an LCM parent binds to a registered group");
            FatalCheck(slots_per_parent <= kInlineOccupancySlots || parent.wide_occupancy != nullptr,
                       "a wide LCM parent binds without its occupancy words");
            parent.slots = slots_per_parent;
            if (!binding_generations_.empty()) [[unlikely]] {
                recordBindingGeneration(parent_idx);
            }
            if (slots_per_parent > 1) {
                parent.first_free_slots.resize(buckets);
                for (std::size_t bucket = 0; bucket < buckets; ++bucket) {
                    parent.first_free_slots[bucket] = static_cast<std::int32_t>(bucket);
                }
            }
            free_parent_ids_.pop_front();
            parent.bound_group = group_id;
            // A newly bound parent gives every bucket its share of holes.
            const auto per_bucket = static_cast<std::int64_t>(static_cast<std::size_t>(slots_per_parent) / buckets);
            for (std::int64_t& holes : group.free_slots_by_bucket) {
                holes += per_bucket;
            }
        }
        FatalCheck(parent.bound_group == group_id && parent.slots == slots_per_parent,
                   "LCM parent binding changed while occupied");
        const std::size_t slot = static_cast<std::size_t>(location.slot_index);
        FatalCheck(slot < static_cast<std::size_t>(parent.slots), "LCM child slot is out of range");
        FatalCheck(!parent.SlotOccupied(slot), "LCM child slot already occupied");
        parent.SetSlotOccupied(slot, true);
        ++parent.occupied_count;
        std::int64_t& bucket_holes = group.free_slots_by_bucket[slot % buckets];
        FatalCheck(bucket_holes > 0, "group free-slot count underflow on occupy");
        --bucket_holes;
        if (slots_per_parent > 1) {
            auto& first = parent.first_free_slots[slot % buckets];
            if (first == location.slot_index) {
                first = slots_per_parent;
                for (std::size_t next = slot + buckets; next < static_cast<std::size_t>(parent.slots);
                     next += buckets) {
                    if (!parent.SlotOccupied(next)) {
                        first = static_cast<std::int32_t>(next);
                        break;
                    }
                }
            }
        }
        if (newly_bound && parent_observers_ != nullptr) {
            notifyParentBound(location.lcm_block_id);
        }
    }

    void notifyParentBound(std::int32_t lcm_block_id) const noexcept {
        for (ParentLifecycleObserver* obs = parent_observers_; obs != nullptr; obs = obs->next_) {
            if (obs->on_bound_ != nullptr) {
                obs->on_bound_(obs->context_, lcm_block_id);
            }
        }
    }

    void notifyParentUnbound(std::int32_t lcm_block_id) const noexcept {
        for (ParentLifecycleObserver* obs = parent_observers_; obs != nullptr; obs = obs->next_) {
            if (obs->on_unbound_ != nullptr) {
                obs->on_unbound_(obs->context_, lcm_block_id);
            }
        }
    }

    using Control = internal_cache_block_ref::CacheBlockControl;
    // Keep ordinary pools' control blocks the same size.
    struct TailControl final : Control {
        using Control::Control;
        std::optional<HostTailPool::Reservation> tails;
    };

    void reserveSpills(std::uint32_t group_id, std::span<const CacheBlockRef> blocks) {
        const auto parts = tails_->Config().parts;
        const auto count = static_cast<std::int64_t>(blocks.size()) * parts;
        _assert(count <= std::numeric_limits<std::int32_t>::max(), "Host reservation exceeds slot range");
        const auto spill_group = tails_->SpillGroupId();
        auto& group = placement(spill_group);
        std::vector<CacheBlockRef> slots(static_cast<std::size_t>(count));
        placeBlocks(spill_group, slots, [&](std::size_t, std::int32_t pending) {
            return nextLocationInBucket(spill_group, group, 0, pending);
        });
        std::span remaining{slots};
        for (const auto& block : blocks) {
            const auto id = ResolveCacheBlockId(group_id, block->Location());
            static_cast<TailControl*>(block.control_)->tails.emplace(tails_->Reserve(id, remaining.first(parts)));
            remaining = remaining.subspan(parts);
        }
    }

    Control* allocateBlockControl(CacheBlockLocation location) {
        if (allocation_generation_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("cache allocation generation exhausted");
        }
        if (tails_) {
            void* storage = control_memory_.allocate(sizeof(TailControl), alignof(TailControl));
            return new (storage) TailControl(*this, location, ++allocation_generation_);
        }
        void* storage = control_memory_.allocate(sizeof(Control), alignof(Control));
        return new (storage) Control(*this, location, ++allocation_generation_);
    }

    friend class internal_cache_block_ref::CacheBlockControl;
    void destroyBlockControl(Control* control) const noexcept {
        if (tails_) {
            auto* host = static_cast<TailControl*>(control);
            host->~TailControl();
            control_memory_.deallocate(host, sizeof(TailControl), alignof(TailControl));
            return;
        }
        control->~Control();
        control_memory_.deallocate(control, sizeof(Control), alignof(Control));
    }

    // Stable slots allocated on demand, independent of physical page IDs.
    // Last-owner release recycles the control only after cancelling observers
    // and releasing its CacheBlock; no stale observer survives slot reuse.
    std::uint64_t allocation_generation_{0};
    std::uint64_t next_binding_generation_{0};
    const std::shared_ptr<HostTailPool> tails_;
    mutable FixedSlotResource control_memory_;
    const std::int32_t num_lcm_blocks_;
    std::int32_t retraction_parent_reserve_{0};
    std::int32_t affinity_threshold_pages_{kDefaultAffinityThresholdPages};
    std::vector<LcmBlock> lcm_blocks_;
    static constexpr std::size_t kMaxPooledGenerationBuffersPerGroup = 64;
    // Sidecar tracking enabled only for pools that use Request-Affinity or
    // slot-reuse generation checks, keeping LcmBlock at one cache line.
    // Per-parent generation arrays are returned to a bounded per-group freelist
    // when a parent unbinds so idle pools do not retain per-parent vectors.
    std::vector<std::uint64_t> binding_generations_;
    std::vector<std::unique_ptr<std::uint64_t[]>> slot_generations_;
    std::vector<std::vector<std::unique_ptr<std::uint64_t[]>>> free_slot_generation_buffers_;
    std::size_t active_slot_generation_buffers_{0};
    // Free parents are interchangeable: release appends and allocation consumes
    // the front. Bound parents have per-group, per-bucket availability indices.
    std::deque<std::int32_t> free_parent_ids_;
    // Dense group IDs and immutable packing are configured at construction.
    // Bucket geometry is fixed by registration before the first allocation.
    std::vector<GroupAvailability> group_availability_;
    const std::size_t num_groups_;
    // Tier-1 dedicated Request-Affinity partial parents, allocated lazily only
    // when a dedicated parent is opened for a group.
    std::vector<std::vector<std::set<ParentOrder>>> dedicated_parents_by_bucket_;
    std::int32_t dedicated_parent_count_{0};
    bool has_host_tracking_{false};
    // Words of a wide parent's occupancy bits; 0 when every packing fits inline.
    std::size_t wide_occupancy_words_{0};
    ParentLifecycleObserver* parent_observers_{nullptr};
};

}  // namespace tokenspeed
