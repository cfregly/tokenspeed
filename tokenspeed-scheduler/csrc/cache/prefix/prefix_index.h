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
#include <compare>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/core/prefetch.h"
#include "cache/core/session_cache_tag.h"
#include "cache/prefix/boundary_tree.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/prefix/prefix_mutation.h"
#include "cache/prefix/segmented_location_index.h"
#include "utils.h"

namespace tokenspeed {

// One cache group's prefix-reuse index: CacheKey -> canonical CacheBlock.
// It decides WHAT is reusable; placement and allocation stay in BlockPool and
// GroupAllocator. Indices are pool-scoped because the same group serves the
// Device and Host tiers; every referenced BlockPool must outlive this index.
class PrefixCacheIndex {
private:
    struct CacheEntry;
    struct CacheEntries;
    struct SlruState;
    using CacheEntryList = std::pmr::list<CacheEntry>;
    using CacheEntryIterator = CacheEntryList::iterator;
    using ConstCacheEntryIterator = CacheEntryList::const_iterator;

    // Index key: oldest access epoch first, then location as a stable
    // tie-break. The key's location is the entry's block location: every change
    // of block_ref or last_access_epoch re-keys through reorderEntry, and
    // NextEvictionRank reports the key's location as the candidate's.
    // Protected SLRU entries live in SlruState's separate maps so LRU tiers
    // execute the exact default comparison with zero bit-packing overhead.
    struct EvictionOrder {
        std::uint64_t last_access_epoch{0};
        std::int32_t lcm_block_id{0};
        std::int32_t slot_index{0};

        [[gnu::always_inline]] constexpr std::strong_ordering operator<=>(const EvictionOrder& other) const noexcept {
            if (const auto cmp = last_access_epoch <=> other.last_access_epoch; cmp != 0) return cmp;
            if (const auto cmp = lcm_block_id <=> other.lcm_block_id; cmp != 0) return cmp;
            return slot_index <=> other.slot_index;
        }
        [[gnu::always_inline]] constexpr bool operator==(const EvictionOrder& other) const noexcept {
            return last_access_epoch == other.last_access_epoch && lcm_block_id == other.lcm_block_id &&
                   slot_index == other.slot_index;
        }
    };
    static_assert(sizeof(EvictionOrder) == 16);

    using EvictionOrderMap = std::map<EvictionOrder, CacheEntryIterator>;

    // All mutations maintain the insertion hint, the last insertion, including
    // erasing its node. std::map checks both neighbours of the hint, so
    // appends and consecutive locations within an epoch, in either direction,
    // insert in amortized constant time; arbitrary epochs/locations still use
    // std::map's ordering.
    class OrderIndex {
    public:
        OrderIndex() = default;
        // The hint points into this very map: a copy or a move would leave it
        // pointing at the original.
        OrderIndex(const OrderIndex&) = delete;
        OrderIndex& operator=(const OrderIndex&) = delete;
        OrderIndex(OrderIndex&&) = delete;
        OrderIndex& operator=(OrderIndex&&) = delete;

        auto begin() const { return entries_.begin(); }
        auto end() const { return entries_.end(); }
        auto rbegin() const { return entries_.rbegin(); }
        auto rend() const { return entries_.rend(); }
        auto lower_bound(EvictionOrder key) const { return entries_.lower_bound(key); }
        auto upper_bound(EvictionOrder key) const { return entries_.upper_bound(key); }
        std::size_t size() const noexcept { return entries_.size(); }

        EvictionOrderMap::iterator Insert(EvictionOrder key, CacheEntryIterator entry) {
            const auto position = entries_.emplace_hint(hint_, key, entry);
            FatalCheck(position->second == entry, "an ordered entry has a unique epoch and location");
            hint_ = position;
            return position;
        }
        EvictionOrderMap::iterator Insert(EvictionOrderMap::node_type& node) noexcept {
            const auto position = entries_.insert(hint_, std::move(node));
            // A successful node insert leaves the node handle empty; check that it did.
            FatalCheck(node.empty(),  // NOLINT(bugprone-use-after-move)
                       "an extracted node restores its unique order key");
            hint_ = position;
            return position;
        }
        EvictionOrderMap::node_type Extract(EvictionOrderMap::iterator position) noexcept {
            if (hint_ == position) hint_ = successor(position);
            return entries_.extract(position);
        }
        void Erase(EvictionOrderMap::iterator position) noexcept {
            if (hint_ == position) hint_ = successor(position);
            entries_.erase(position);
        }

    private:
        // Re-keying to a new epoch leaves the hint on the last node, whose
        // std::next climbs the tree's whole right edge; the map reaches that
        // node in O(1) as end()'s predecessor.
        EvictionOrderMap::const_iterator successor(EvictionOrderMap::const_iterator position) const noexcept {
            return position == std::prev(entries_.end()) ? entries_.end() : std::next(position);
        }

        EvictionOrderMap entries_;
        EvictionOrderMap::const_iterator hint_{entries_.end()};
    };

    // Available-order map with an optional SLRU hook (null on LRU tiers), kept
    // off OrderIndex so common_order and disk_common_order pay zero extra bytes.
    class AvailableOrderIndex : public OrderIndex {
    public:
        void SetSlruHook(SlruState* hook) noexcept { slru_hook_ = hook; }
        SlruState* SlruHook() const noexcept { return slru_hook_; }

    private:
        SlruState* slru_hook_{nullptr};
    };

    // Owns one ordered-index registration: its node leaves the order with it.
    // The map outlives all registrations; stable entries never move this handle.
    class OrderRegistration {
    public:
        OrderRegistration() = default;
        OrderRegistration(const OrderRegistration&) = delete;
        OrderRegistration& operator=(const OrderRegistration&) = delete;
        ~OrderRegistration() { Reset(); }

        void Insert(OrderIndex& order, EvictionOrder key, CacheEntryIterator entry) {
            FatalCheck(order_ == nullptr, "an order registration is inserted once");
            position_ = order.Insert(key, entry);
            order_ = &order;
        }
        bool Registered() const noexcept { return order_ != nullptr; }
        void Rekey(EvictionOrder key) noexcept {
            FatalCheck(Registered(), "only a registered entry can change age or location");
            auto node = order_->Extract(position_);
            node.key() = key;
            position_ = order_->Insert(node);
        }
        void MoveTo(OrderIndex& target, EvictionOrder key) noexcept {
            FatalCheck(Registered(), "only a registered entry can move between orders");
            if (order_ == &target) {
                Rekey(key);
                return;
            }
            auto node = order_->Extract(position_);
            node.key() = key;
            position_ = target.Insert(node);
            order_ = &target;
        }
        void Reset() noexcept {
            if (order_ == nullptr) return;
            order_->Erase(position_);
            order_ = nullptr;
        }
        // A hint for Reset or Rekey: prefetches the registered node's value.
        void Prefetch() const noexcept {
            if (order_ != nullptr) PrefetchObject(*position_);
        }

    protected:
        OrderIndex* order_{nullptr};
        EvictionOrderMap::iterator position_{};
    };

    // The available-order registration, which a pinned entry suspends: it
    // keeps the extracted node, so restoring the order never allocates during
    // a block destructor. Only this one pays for a node handle.
    class SuspendableOrderRegistration : private OrderRegistration {
    public:
        SuspendableOrderRegistration() = default;
        // A suspended node is not in the order: it leaves with the handle.
        ~SuspendableOrderRegistration() {
            if (Suspended()) order_ = nullptr;
        }

        void Insert(AvailableOrderIndex& order, EvictionOrder key, CacheEntryIterator entry) {
            OrderRegistration::Insert(order, key, entry);
        }
        SlruState* SlruHook() const noexcept {
            return order_ != nullptr ? static_cast<const AvailableOrderIndex*>(order_)->SlruHook() : nullptr;
        }
        bool Suspended() const noexcept { return !suspended_.empty(); }
        void Suspend() noexcept {
            FatalCheck(Registered(), "only a registered entry can be suspended");
            if (!Suspended()) suspended_ = order_->Extract(position_);
        }
        void Resume() noexcept {
            FatalCheck(Suspended(), "only a suspended order node can be restored");
            position_ = order_->Insert(suspended_);
        }
        void Rekey(EvictionOrder key) noexcept {
            if (Suspended()) {
                suspended_.key() = key;
                return;
            }
            OrderRegistration::Rekey(key);
        }
        void MoveTo(AvailableOrderIndex& target, EvictionOrder key) noexcept {
            if (Suspended()) {
                suspended_.key() = key;
                order_ = &target;
                return;
            }
            OrderRegistration::MoveTo(target, key);
        }
        // A suspended node is not in the order: nothing to prefetch.
        void Prefetch() const noexcept {
            if (!Suspended()) OrderRegistration::Prefetch();
        }

    private:
        EvictionOrderMap::node_type suspended_{};
    };

public:
    // Primary eviction ordering coordinate: SLRU tier (0 = Probationary,
    // 1 = Protected; always 0 when SLRU is disabled) before access epoch.
    struct EvictionRank {
        std::uint8_t slru_tier{0};
        std::uint64_t epoch{0};

        [[gnu::always_inline]] constexpr std::strong_ordering operator<=>(const EvictionRank& other) const noexcept {
            if (const auto cmp = slru_tier <=> other.slru_tier; cmp != 0) return cmp;
            return epoch <=> other.epoch;
        }
        [[gnu::always_inline]] constexpr bool operator==(const EvictionRank& other) const noexcept {
            return slru_tier == other.slru_tier && epoch == other.epoch;
        }
    };

    // The part of an entry's metadata an eviction policy ranks it by. Epoch
    // traversals copy it for every entry they scan; the session owner would
    // cost each one another cache line and a reference count. A field the
    // policy starts ranking by belongs here.
    struct EvictionMetadata {
        std::uint64_t last_access_epoch{0};
        std::int32_t logical_block_index{-1};
        CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
        bool was_acquired{false};
        // SLRU tier on a pool with SLRU enabled: 0 = Probationary,
        // 1 = Protected. Occupies existing tail padding (zero extra bytes).
        std::uint8_t slru_tier{0};
    };
    static_assert(sizeof(EvictionMetadata) == 24);

    // Read-only admission snapshot from one index lookup; owns no block.
    struct CachedBlockMetadata {
        EvictionMetadata eviction;
        // The largest epoch any acquisition or publication touched the entry
        // with. eviction.last_access_epoch can move back below it (a
        // publication under an older epoch,
        // CacheCoordinator::MarkSupersededStateInput); this one never does.
        std::uint64_t max_access_epoch{0};
        SessionCacheOwner session;
        // Demote dated the entry back and no access has touched it since. A
        // session's demotion (DemoteSessions) and a superseded input date an
        // entry back too, but never set this.
        bool demoted{false};
    };

    // Non-owning traversal state, bound on first use to one index/pool. The
    // index and pool must outlive it; do not insert, erase, or re-key entries
    // in that tier until traversal is finished. Use a fresh cursor per plan.
    class EvictionCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_iterator next_{};
        std::uint8_t tier_{0};
    };

    // Traverses only keys present in both configured pools, in the source
    // pool's newest-first order. Like EvictionCursor, it borrows the index
    // and pools for one read-only planning pass.
    class CommonCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_reverse_iterator next_{};
    };

    // Traverses keys present on both Host and Disk in oldest-first Host
    // eviction order (SLRU Probationary before Protected when enabled).
    // Borrows the index for one read-only planning pass.
    class DiskCommonCursor {
        friend class PrefixCacheIndex;
        const CacheEntries* cache_index_{nullptr};
        EvictionOrderMap::const_iterator next_{};
        std::uint8_t tier_{0};
    };

    struct DiskCommonEntry {
        const CacheKey* key;
        CacheBlockLocation location;
        std::uint64_t last_access_epoch;
        std::uint8_t slru_tier{0};
        std::int32_t logical_block_index{-1};
    };

    // Lightweight 4-byte residency snapshot without metadata/session copies.
    struct ResidencySnapshot {
        bool present{false};
        bool pinned{false};
        bool has_disk_peer{false};
        bool demoted{false};
    };

    // One unpinned entry, paired with the metadata an eviction policy reads.
    struct EvictionCandidate {
        CacheBlockLocation location;
        EvictionMetadata metadata;
    };

    // The entries of one LCM parent on a tier that tracks them
    // (TrackParentEntries): how many there are, the newest
    // last_access_epoch among them, and how many carry it. A parent whose
    // every occupied child is an entry can be emptied by eviction alone, no
    // earlier in the eviction order than its newest entry.
    struct ParentEntries {
        std::int32_t count{0};
        std::int32_t count_at_newest{0};
        std::uint64_t newest_access_epoch{0};
    };

    // A read-only policy snapshot; inspecting it neither pins nor touches the
    // entry. Take a fresh snapshot after any ownership or index mutation.
    struct CachedBlockSnapshot {
        CacheBlockLocation location;
        CachedBlockMetadata metadata;
        bool pinned;
        bool has_disk_peer{false};
    };

    struct CommonEntry {
        const CacheKey* key;
        CachedBlockSnapshot source;
        CachedBlockSnapshot peer;
    };

    // The entry at one location while Evict may take it: the index is its
    // block's only owner (FindEvictable). It borrows the entry, so it is
    // neither copied nor moved, and lasts only until this tier's entries or
    // the block's owners change: read what the eviction needs, then hand it
    // to Evict. Its reads and Evict check that no entry joined, left or
    // moved (Relocate) in the tier since FindEvictable, and Evict that the
    // block is still unshared.
    // A failed read throws; a failed Evict aborts, since its caller may have
    // recorded the eviction already. An empty handle -- no entry there, a
    // pinned one, or one already evicted -- is false.
    class EvictableEntry {
    public:
        EvictableEntry(const EvictableEntry&) = delete;
        EvictableEntry& operator=(const EvictableEntry&) = delete;

        explicit operator bool() const noexcept { return cache_index_ != nullptr; }
        const CacheKey& key() const { return entry().key; }
        CachedBlockMetadata metadata() const { return metadataOf(entry()); }
        // Only a tracked pair can treat a missing common link as an absent copy.
        bool TracksCommonEntries(const BlockPool& peer_pool) const {
            checkMembership();
            return cache_index_->common_peer.pool == &peer_pool;
        }
        bool HasCommonCopy(const BlockPool& pool) const {
            return TracksCommonEntries(pool) && entry_->common_peer != nullptr;
        }
        // Acquires the paired common copy when it belongs to `pool`, or
        // returns an empty CacheBlockRef otherwise. On success, the peer stays
        // pinned (including Host boundary pin accounting) until the returned
        // reference and any copies of it are released.
        CacheBlockRef AcquireCommonCopy(const BlockPool& pool) const {
            if (!HasCommonCopy(pool)) return {};
            return entry().common_peer->block_ref;
        }
        // The boundary-tree node the entry holds (TrackBoundaries), still
        // counting the entry; null in an index never bound.
        BoundaryTree::Node* boundary_node() const {
            const CacheEntry& found = entry();
            return found.boundary ? &found.boundary.node() : nullptr;
        }

    private:
        friend class PrefixCacheIndex;
        EvictableEntry() = default;
        EvictableEntry(CacheEntries& cache_index, CacheEntryIterator entry)
            : cache_index_{&cache_index}, entry_{entry}, membership_{cache_index.membership} {}

        void checkMembership() const {
            _assert(cache_index_ != nullptr, "an empty eviction handle has no entry");
            _assert(cache_index_->membership == membership_, "an eviction handle outlived a change to its tier");
        }
        const CacheEntry& entry() const {
            checkMembership();
            return *entry_;
        }

        CacheEntries* cache_index_{nullptr};
        CacheEntryIterator entry_{};
        // The tier's CacheEntries::membership when the entry was found.
        std::uint64_t membership_{0};
    };

    explicit PrefixCacheIndex(std::uint32_t group_id) : group_id_{group_id} {}

    PrefixCacheIndex(const PrefixCacheIndex&) = delete;
    PrefixCacheIndex& operator=(const PrefixCacheIndex&) = delete;
    PrefixCacheIndex(PrefixCacheIndex&&) = default;
    PrefixCacheIndex& operator=(PrefixCacheIndex&&) = default;

    // Maintain the intersection of one source/peer pair. The secondary index
    // owns no blocks and follows source recency; ownership is read by cursors.
    void TrackCommonEntries(const BlockPool& source_pool, const BlockPool& peer_pool) {
        _assert(&source_pool != &peer_pool, "common entries need distinct pools");
        CacheEntries& source = cacheEntries(source_pool);
        CacheEntries& peer = cacheEntries(peer_pool);
        _assert(source.common_peer.entries == nullptr && peer.common_peer.entries == nullptr,
                "common pools are configured once");
        source.common_peer = {.pool = &peer_pool, .entries = &peer};
        source.common_source = true;
        peer.common_peer = {.pool = &source_pool, .entries = &source};
        for (auto it = source.entries.begin(); it != source.entries.end(); ++it) {
            linkCommonEntry(source, it);
        }
    }

    // Maintain the Host/Disk intersection in Host oldest-first eviction order,
    // plus per-parent Disk-common counts on Host.
    void TrackDiskCommonEntries(const BlockPool& host_pool, const BlockPool& disk_pool) {
        _assert(&host_pool != &disk_pool, "disk-common entries need distinct pools");
        CacheEntries& host = cacheEntries(host_pool);
        CacheEntries& disk = cacheEntries(disk_pool);
        _assert(host.disk_peer == nullptr && disk.disk_peer == nullptr, "disk-common pools are configured once");
        host.disk_peer = &disk;
        host.disk_source = true;
        disk.disk_peer = &host;
        const auto parent_slots = static_cast<std::size_t>(host_pool.NumLcmBlocks()) + 1;
        host.disk_common_by_parent.assign(parent_slots, 0);
        host.disk_common_parent_pos.assign(parent_slots, CacheEntries::kNoParentPos);
        host.disk_common_parents.clear();
        host.pinned_by_parent.assign(parent_slots, 0);
        for (auto it = host.entries.begin(); it != host.entries.end(); ++it) {
            const auto lcm_id = static_cast<std::size_t>(it->block_ref->Location().lcm_block_id);
            it->pin_binding.Bind(it->block_ref, &host.pinned_entries, it->boundary.HostPinnedCounter(),
                                 &host.pinned_by_parent[lcm_id]);
            linkDiskCommonEntry(host, it);
        }
    }

    // Every entry of these tiers holds the boundary-tree node of its hash
    // (BoundaryTree::Hold) for as long as it is indexed, so the node follows
    // the entries: present on a tier while some group indexes the hash there,
    // a checkpoint there while a State group does. `state` and `closed` give
    // this group's kind. The coordinator binds each index once, before
    // anything is registered; an index never bound holds nothing.
    void TrackBoundaries(BoundaryTree& tree, const BlockPool& device_pool, const BlockPool* host_pool,
                         const BlockPool* disk_pool, bool state, bool closed) {
        const auto bind = [&](const BlockPool& pool, CacheTier tier) {
            CacheEntries& cache_index = cacheEntries(pool);
            _assert(cache_index.boundary_tree == nullptr && cache_index.entries.empty(),
                    "an index tier binds its boundary tree once, before anything is registered");
            cache_index.boundary_tree = &tree;
            cache_index.boundary_entry_kind = BoundaryTree::EntryKind{.tier = tier, .state = state, .closed = closed};
        };
        bind(device_pool, CacheTier::kDevice);
        if (host_pool != nullptr) {
            bind(*host_pool, CacheTier::kHost);
        }
        if (disk_pool != nullptr) {
            bind(*disk_pool, CacheTier::kDisk);
        }
    }

    // Keeps ParentEntries for every LCM parent of `pool`'s tier from now on.
    // The coordinator tracks the Device tier of each group it caches, before
    // anything is registered there.
    void TrackParentEntries(const BlockPool& pool) {
        _assert(!pool.IsL1MappedHostGroup(group_id_), "L1 mapped host groups do not track LCM parent entries");
        CacheEntries& cache_index = cacheEntries(pool);
        _assert(cache_index.parent_entries.empty() && cache_index.entries.empty(),
                "an index tier tracks its parents once, before anything is registered");
        cache_index.parent_entries.resize(static_cast<std::size_t>(pool.NumLcmBlocks()) + 1);
    }

    // ParentEntries indexed by LCM block id; empty for a tier that does not
    // track them.
    std::span<const ParentEntries> EntriesByParent(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? std::span<const ParentEntries>{} : cache_index->parent_entries;
    }

    // Enables 2-tier Probationary/Protected SLRU on `pool`'s tier with an
    // explicit per-index Protected block cap. Must be configured before any
    // entry is registered on `pool`.
    void EnableSlru(const BlockPool& pool, std::int64_t protected_capacity) {
        _assert(protected_capacity >= 0, "SLRU protected capacity must be non-negative");
        CacheEntries& cache_index = cacheEntries(pool);
        _assert(cache_index.entries.empty(), "configure SLRU before registering entries");
        const bool track_host_leaves = cache_index.boundary_tree != nullptr && cache_index.boundary_entry_kind.closed;
        cache_index.slru =
            std::make_unique<SlruState>(protected_capacity, std::function<bool(std::uint64_t)>{}, track_host_leaves);
        cache_index.available_order.SetSlruHook(cache_index.slru.get());
    }

    // Enables 2-tier SLRU on `pool`'s tier with a pool-wide budget callback
    // shared across multiple cached groups. `reserve_protected(refresh_epoch)`
    // demotes globally oldest Protected entries across groups as needed and
    // returns true if one entry of this group may be promoted.
    void EnableSlruWithPoolBudget(const BlockPool& pool, std::function<bool(std::uint64_t)> reserve_protected) {
        _assert(static_cast<bool>(reserve_protected), "pool-wide SLRU requires a reservation callback");
        CacheEntries& cache_index = cacheEntries(pool);
        _assert(cache_index.entries.empty(), "configure SLRU before registering entries");
        const bool track_host_leaves = cache_index.boundary_tree != nullptr && cache_index.boundary_entry_kind.closed;
        cache_index.slru = std::make_unique<SlruState>(0, std::move(reserve_protected), track_host_leaves);
        cache_index.available_order.SetSlruHook(cache_index.slru.get());
    }

    bool SlruEnabled(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index != nullptr && cache_index->slru != nullptr;
    }

    std::int64_t SlruProtectedCount(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return (cache_index == nullptr || cache_index->slru == nullptr) ? 0 : cache_index->slru->protected_count;
    }

    // Oldest access epoch among unpinned Protected entries on `pool`, or
    // nullopt if none are available for demotion. Lazily suspends pinned
    // Protected entries it encounters so repeated queries stay O(1) amortized.
    std::optional<std::uint64_t> OldestEvictableProtectedEpoch(const BlockPool& pool) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || cache_index->slru == nullptr) {
            return std::nullopt;
        }
        SlruState& slru = *cache_index->slru;
        while (!slru.protected_demotion_order.empty()) {
            const auto it = slru.protected_demotion_order.begin();
            if (!it->second->block_ref.unique()) {
                suspendEntry(*it->second);
                continue;
            }
            return it->first.last_access_epoch;
        }
        return std::nullopt;
    }

    // Demotes the oldest unpinned Protected entry on `pool` (deepest logical
    // block first at equal epoch) back to Probationary at
    // `max(entry.epoch, refresh_epoch)`. False if none exist.
    bool DemoteOldestProtected(const BlockPool& pool, std::uint64_t refresh_epoch) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || cache_index->slru == nullptr) {
            return false;
        }
        return demoteOldestProtected(*cache_index, refresh_epoch);
    }

    // Backfills an unknown logical block index (< 0) once a caller knows the
    // entry's exact prefix position (e.g., SharedL2Pool hits without checkpoints).
    void SetLogicalBlockIndexIfMissing(const BlockPool& pool, const CacheKey& key, std::int32_t logical_block_index) {
        if (logical_block_index < 0) {
            return;
        }
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end() || entry_it->logical_block_index >= 0) {
            return;
        }
        if (cache_index->slru != nullptr && entry_it->slru_tier != 0) {
            const SlruProtectedKey old_key = makeSlruProtectedKey(*entry_it);
            entry_it->logical_block_index = logical_block_index;
            cache_index->slru->RekeyProtectedDemotion(*entry_it, old_key, makeSlruProtectedKey(*entry_it));
        } else {
            entry_it->logical_block_index = logical_block_index;
        }
    }

    // Updates SLRU's closed-group Host leaf index when `key`'s boundary node
    // enters or leaves the Host leaf set (`OnHost() && children_on_host == 0`).
    void OnHostLeafStatusChanged(const BlockPool& pool, const CacheKey& key, bool is_host_leaf) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || cache_index->slru == nullptr || !cache_index->slru->track_host_leaves) {
            return;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end() || !entry_it->boundary) {
            return;
        }
        SlruState& slru = *cache_index->slru;
        const EvictionOrder order_key = evictionOrder(*entry_it);
        const std::uint8_t tier = entry_it->slru_tier;
        if (is_host_leaf) {
            if (entry_it->available_order.Suspended()) {
                if (!slru.suspended_leaf_nodes.contains(&*entry_it)) {
                    const auto [inserted_it, inserted] = slru.host_leaf_order[tier].emplace(order_key, entry_it);
                    if (inserted) {
                        auto node = slru.host_leaf_order[tier].extract(inserted_it);
                        slru.suspended_leaf_nodes.emplace(&*entry_it, std::pair{tier, std::move(node)});
                    }
                }
            } else {
                slru.host_leaf_order[tier].emplace(order_key, entry_it);
            }
            if (entry_it->disk_peer != nullptr) {
                slru.disk_clean_host_leaf_order[tier].emplace(order_key, entry_it);
            }
        } else {
            if (entry_it->available_order.Suspended()) {
                slru.suspended_leaf_nodes.erase(&*entry_it);
            } else {
                slru.host_leaf_order[tier].erase(order_key);
            }
            if (entry_it->disk_peer != nullptr) {
                slru.disk_clean_host_leaf_order[tier].erase(order_key);
            }
        }
    }

    // Registers block_ref under key. If key already has a canonical block,
    // block_ref is replaced with a reference to that block.
    void Register(const BlockPool& pool, CacheBlockRef& block_ref, const CacheKey& key, std::uint64_t access_epoch,
                  std::int32_t logical_block_index, CacheBoundaryKind boundary_kind,
                  std::vector<std::pair<CacheKey, CacheBlockRef>>* newly_cached, SessionCacheOwner session) {
        _assert(block_ref && block_ref.IsOwnedBy(pool), "cache block must belong to the target pool");
        _assert(pool.BoundGroup(block_ref->Location().lcm_block_id) == group_id_,
                "cache block must belong to the prefix index group");
        validateKey(key);
        CacheEntries& cache_index = cacheEntries(pool);
        CacheEntryIterator existing_it = findEntry(cache_index, block_ref->Location());
        if (existing_it != cache_index.entries.end()) {
            _assert(existing_it->key == key, "one cache block location cannot change cache key");
            if (existing_it->boundary_kind < boundary_kind) {
                existing_it->boundary_kind = boundary_kind;
            }
            mergeSession(*existing_it, session);
            touchEntry(cache_index, *existing_it, access_epoch, SlruTouch::kKeepTier);
            return;
        }
        // One key lookup finds the canonical entry or indexes a new one,
        // created with its key; a throw on the way leaves neither.
        const auto [entry_it, inserted] = cache_index.by_key.FindOrInsert(key, [&] {
            _assert(!block_ref.HasPinnedCounterBinding(), "a cache block can belong to at most one PrefixCacheIndex");
            return cache_index.entries.emplace(cache_index.entries.end(), key);
        });
        if (!inserted) {
            if (entry_it->boundary_kind < boundary_kind) {
                entry_it->boundary_kind = boundary_kind;
            }
            mergeSession(*entry_it, session);
            touchEntry(cache_index, *entry_it, access_epoch, SlruTouch::kKeepTier);
            block_ref = entry_it->block_ref;
            return;
        }

        ++cache_index.membership;
        CacheEntry& entry = *entry_it;
        entry.block_ref = block_ref;
        entry.last_access_epoch = session && session->demoted ? 0 : access_epoch;
        entry.logical_block_index = logical_block_index;
        entry.boundary_kind = boundary_kind;
        entry.max_access_epoch = access_epoch;
        entry.session = std::move(session);
        cache_index.by_location.Set(entry_it->block_ref->Location(), entry_it);
        countInParent(cache_index, entry_it->block_ref->Location(), entry.last_access_epoch);
        entry.available_order.Insert(cache_index.available_order, evictionOrder(entry), entry_it);
        if (cache_index.boundary_tree != nullptr) {
            // The tree keys its nodes by content hash alone.
            _assert(key.namespace_id == kDefaultCacheNamespaceId, "a tracked boundary lies in the default namespace");
            entry_it->boundary =
                cache_index.boundary_tree->HoldEntry(key.content_hash, cache_index.boundary_entry_kind);
            if (cache_index.boundary_entry_kind.tier == CacheTier::kDevice &&
                cache_index.boundary_tree->RanksDeviceSegments()) {
                entry.boundary.node().AttachDeviceMember({.block = &entry.block_ref,
                                                          .epoch = &entry.last_access_epoch,
                                                          .position_rank = -std::max(entry.logical_block_index, 0),
                                                          .group_id = key.group_id,
                                                          .page_offset = key.page_offset});
                entry.ranked_device_member = true;
            }
        }
        if (cache_index.boundary_tree && cache_index.boundary_entry_kind.state) {
            entry.checkpoints = cache_index.boundary_tree->GdsCheckpoints();
            if (entry.checkpoints && cache_index.boundary_entry_kind.tier == CacheTier::kDevice) {
                entry.use_observer.Observe(entry.block_ref, recordCheckpointRelease, &entry);
            }
        }
        linkCommonEntry(cache_index, entry_it);
        linkDiskCommonEntry(cache_index, entry_it);
        if (cache_index.slru != nullptr) [[unlikely]] {
            cache_index.slru->OnRegister(entry_it);
        }
        std::int32_t* parent_pinned_counter = nullptr;
        if (!cache_index.pinned_by_parent.empty()) {
            const auto lcm_id = static_cast<std::size_t>(entry.block_ref->Location().lcm_block_id);
            parent_pinned_counter = &cache_index.pinned_by_parent[lcm_id];
        }
        entry.pin_binding.Bind(entry.block_ref, &cache_index.pinned_entries, entry.boundary.HostPinnedCounter(),
                               parent_pinned_counter);
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                const bool is_dem = entry.demoted || (entry.session && entry.session->demoted);
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryRegister,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .flag = is_dem,
                    .key = key,
                });
            }
        }
        if (newly_cached != nullptr) {
            newly_cached->emplace_back(key, block_ref);
        }
    }

    // Registers blocks[j] under keys[j]. blocks is the caller's own storage
    // (GroupAllocator::BlocksToPublish for a request table): a block that
    // dedupes against an existing canonical entry is replaced in place.
    // first_logical_block is the logical prefix position of blocks[0].
    void RegisterFullBlocks(const BlockPool& pool, std::span<CacheBlockRef> blocks, std::span<const CacheKey> keys,
                            std::uint64_t access_epoch, std::int32_t first_logical_block,
                            CacheBoundaryKind boundary_kind,
                            std::vector<std::pair<CacheKey, CacheBlockRef>>* newly_cached,
                            const SessionCacheOwner& session) {
        _assert(first_logical_block >= 0, "first_logical_block must be >= 0");
        _assert(blocks.size() == keys.size(), "one key per published block");
        for (std::size_t j = 0; j < keys.size(); ++j) {
            CacheBlockRef& block_ref = blocks[j];
            if (!block_ref) {
                continue;
            }
            Register(pool, block_ref, keys[j], access_epoch, first_logical_block + static_cast<std::int32_t>(j),
                     boundary_kind, newly_cached, session);
        }
    }

    bool Contains(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index != nullptr && findEntry(*cache_index, key) != cache_index->entries.end();
    }
    std::optional<CacheBlockLocation> LocationOf(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return std::nullopt;
        const auto entry = findEntry(*cache_index, key);
        if (entry == cache_index->entries.end()) return std::nullopt;
        return entry->block_ref->Location();
    }
    const CacheBlock* PeekBlock(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return nullptr;
        const auto entry = findEntry(*cache_index, key);
        return entry == cache_index->entries.end() ? nullptr : entry->block_ref.operator->();
    }
    bool Contains(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index != nullptr && findEntry(*cache_index, location) != cache_index->entries.end();
    }
    // Any-tier lookup that also checks identity, not just location.
    bool Contains(const CacheBlockRef& block_ref) const {
        if (!block_ref) {
            return false;
        }
        return std::ranges::any_of(cache_entries_by_pool_, [&](const auto& item) {
            const auto entry = item.second->by_location.Find(block_ref->Location());
            return entry != item.second->entries.end() && entry->block_ref == block_ref;
        });
    }

    struct CleaningRegistration {};
    class CleaningSource {
    public:
        CleaningSource() = default;
        CleaningSource(const CleaningSource&) = delete;
        CleaningSource& operator=(const CleaningSource&) = delete;
        CleaningSource(CleaningSource&&) noexcept = default;
        CleaningSource& operator=(CleaningSource&&) noexcept = default;
        const CacheBlockRef& Block() const { return block_; }
        explicit operator bool() const { return static_cast<bool>(block_); }

    private:
        friend class PrefixCacheIndex;
        CleaningSource(std::shared_ptr<const CleaningRegistration> registration, CacheBlockRef block)
            : registration_{std::move(registration)}, block_{std::move(block)} {}
        // One registration travels with exactly one source owner. Its count
        // distinguishes maintenance pins from newer request/peer use.
        std::shared_ptr<const CleaningRegistration> registration_;
        CacheBlockRef block_;
    };

    CleaningSource AcquireCleaningSource(const BlockPool& pool, const CacheKey& key) {
        auto* entries = findCacheEntries(pool);
        if (!entries) return {};
        auto entry = findEntry(*entries, key);
        if (entry == entries->entries.end()) return {};
        if (!entry->cleaning_registration) entry->cleaning_registration = std::make_shared<CleaningRegistration>();
        return CleaningSource{entry->cleaning_registration, entry->block_ref};
    }

    CacheBlockRef Find(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return {};
        }
        return entry_it->block_ref;
    }

    std::optional<CachedBlockSnapshot> Inspect(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return CachedBlockSnapshot{
            .location = entry_it->block_ref->Location(),
            .metadata = metadataOf(*entry_it),
            .pinned = !entry_it->block_ref.unique(),
            .has_disk_peer = entry_it->disk_peer != nullptr,
        };
    }

    ResidencySnapshot InspectResidency(const BlockPool& pool, const CacheKey& key) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) {
            return {};
        }
        return ResidencySnapshot{
            .present = true,
            .pinned = !entry_it->block_ref.unique(),
            .has_disk_peer = entry_it->disk_peer != nullptr,
            .demoted = entry_it->demoted,
        };
    }

    // The key this tier publishes `block_ref` under, when the entry's block is
    // this very block (identity, not just location). A retraction asks this
    // of each data slot to decide which tier images it.
    std::optional<CacheKey> KeyOf(const BlockPool& pool, const CacheBlockRef& block_ref) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || !block_ref) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, block_ref->Location());
        if (entry_it == cache_index->entries.end() || entry_it->block_ref != block_ref) {
            return std::nullopt;
        }
        return entry_it->key;
    }
    // The key of the entry at `location` on this tier, if one is there.
    std::optional<CacheKey> KeyOf(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return entry_it->key;
    }

    // The boundary-tree node held by the entry at `location` on this tier, in
    // O(1) via the location index; null when absent or unbound.
    const BoundaryTree::Node* BoundaryOf(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return nullptr;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->boundary) {
            return nullptr;
        }
        return &entry_it->boundary.node();
    }

    // Monotonic mutation counter for entries joining, leaving, or relocating on
    // `pool`'s tier.
    std::uint64_t Membership(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->membership;
    }

    void SetCleaningMinTokens(const BlockPool& pool, std::int32_t min_tokens) {
        cacheEntries(pool).cleaning_min_tokens = min_tokens;
    }

    std::uint64_t QualifyingFirstAcquires(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->qualifying_first_acquires;
    }

    std::uint64_t QualifyingUndemotions(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : cache_index->qualifying_undemotions;
    }

    std::optional<CachedBlockMetadata> MetadataFor(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end()) {
            return std::nullopt;
        }
        return metadataOf(*entry_it);
    }

    // The next potentially evictable (slru_tier, epoch) rank. Entries known to
    // be pinned have already left available_order and rejoin it when their
    // last owner leaves. Reading the order key does not inspect owners or
    // advance the cursor.
    std::optional<EvictionRank> PeekEvictionRank(const BlockPool& pool, EvictionCursor& cursor) const {
        return peekEvictionRankImpl<false>(pool, cursor);
    }

    // Same as PeekEvictionRank, restricted to current Host leaves when SLRU
    // leaf tracking is active on a prefix-closed Host tier.
    std::optional<EvictionRank> PeekHostLeafEvictionRank(const BlockPool& pool, EvictionCursor& cursor) const {
        return peekEvictionRankImpl<true>(pool, cursor);
    }

    std::optional<std::uint64_t> PeekEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor) const {
        const auto rank = PeekEvictionRank(pool, cursor);
        return rank ? std::optional<std::uint64_t>{rank->epoch} : std::nullopt;
    }

    // Resume after replaying a saved prefix of complete (slru_tier, epoch)
    // ranks. Seek by key: a pre-scan can extract pinned nodes, invalidating a
    // saved next iterator.
    void SeekAfterEvictionRank(const BlockPool& pool, EvictionCursor& cursor, EvictionRank rank) const {
        seekAfterEvictionRankImpl<false>(pool, cursor, rank);
    }

    void SeekAfterHostLeafEvictionRank(const BlockPool& pool, EvictionCursor& cursor, EvictionRank rank) const {
        seekAfterEvictionRankImpl<true>(pool, cursor, rank);
    }

    void SeekAfterEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor, std::uint64_t epoch) const {
        SeekAfterEvictionRank(pool, cursor, EvictionRank{.slru_tier = 0, .epoch = epoch});
    }

    // Appends a complete unpinned (slru_tier, epoch) batch, skipping fully
    // pinned batches up to max_rank. False means either exhaustion or a later
    // rank; PeekEvictionRank distinguishes them. A later rank stays unread for
    // the next call.
    bool NextEvictionRank(const BlockPool& pool, EvictionCursor& cursor, EvictionRank max_rank,
                          std::vector<EvictionCandidate>& out) const {
        return nextEvictionRankImpl<false>(pool, cursor, max_rank, out);
    }

    bool NextHostLeafEvictionRank(const BlockPool& pool, EvictionCursor& cursor, EvictionRank max_rank,
                                  std::vector<EvictionCandidate>& out) const {
        return nextEvictionRankImpl<true>(pool, cursor, max_rank, out);
    }

    // Appends a complete unpinned epoch (tier 0), skipping fully pinned epochs
    // up to max_access_epoch. Callers traversing SLRU-enabled tiers should use
    // NextEvictionRank instead.
    bool NextEvictionEpoch(const BlockPool& pool, EvictionCursor& cursor, std::uint64_t max_access_epoch,
                           std::vector<EvictionCandidate>& out) const {
        return NextEvictionRank(pool, cursor, EvictionRank{.slru_tier = 0, .epoch = max_access_epoch}, out);
    }

    // Borrowed keys and snapshots neither pin blocks nor update recency.
    // Start a fresh cursor after any index or ownership change.
    std::optional<CommonEntry> NextCommonRecentEntry(const BlockPool& source_pool, CommonCursor& cursor) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(source_pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.next_ = cursor.cache_index_->common_order.rbegin();
        }
        if (cursor.next_ == cursor.cache_index_->common_order.rend()) {
            return std::nullopt;
        }
        const CacheEntry& source = *(cursor.next_++)->second;
        const CacheEntry& peer = *source.common_peer;
        return CommonEntry{
            .key = &source.key,
            .source = CachedBlockSnapshot{.location = source.block_ref->Location(),
                                          .metadata = metadataOf(source),
                                          .pinned = !source.block_ref.unique(),
                                          .has_disk_peer = source.disk_peer != nullptr},
            .peer = CachedBlockSnapshot{.location = peer.block_ref->Location(),
                                        .metadata = metadataOf(peer),
                                        .pinned = !peer.block_ref.unique(),
                                        .has_disk_peer = peer.disk_peer != nullptr},
        };
    }

    std::size_t NumCommonEntries(const BlockPool& source_pool) const noexcept {
        const CacheEntries* cache_index = findCacheEntries(source_pool);
        return cache_index == nullptr ? 0 : cache_index->common_order.size();
    }

    std::size_t NumHostLeaves(const BlockPool& pool) const noexcept {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr || cache_index->slru == nullptr || !cache_index->slru->track_host_leaves) {
            return 0;
        }
        const SlruState& slru = *cache_index->slru;
        return slru.host_leaf_order[0].size() + slru.host_leaf_order[1].size() + slru.suspended_leaf_nodes.size();
    }

    std::size_t NumDiskCommonEntries(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr) {
            return 0;
        }
        return cache_index->disk_common_order.size() +
               (cache_index->slru != nullptr ? cache_index->slru->protected_disk_common_order.size() : 0);
    }

    std::span<const std::int32_t> DiskCommonByParent(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        return cache_index == nullptr ? std::span<const std::int32_t>{} : cache_index->disk_common_by_parent;
    }

    // Compact list of Host LCM parent ids currently holding >= 1 Disk-backed entry.
    std::span<const std::int32_t> DiskCommonParents(const BlockPool& host_pool) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        return cache_index == nullptr ? std::span<const std::int32_t>{} : cache_index->disk_common_parents;
    }

    // O(1) pinned entry count within a specific Host LCM parent (tracked when TrackDiskCommonEntries is active).
    std::int32_t PinnedInParent(const BlockPool& host_pool, std::int32_t lcm_id) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr || lcm_id < 0 ||
            static_cast<std::size_t>(lcm_id) >= cache_index->pinned_by_parent.size()) {
            return 0;
        }
        return cache_index->pinned_by_parent[static_cast<std::size_t>(lcm_id)];
    }

    std::optional<EvictionRank> PeekDiskCommonRank(const BlockPool& host_pool, DiskCommonCursor& cursor,
                                                   bool host_leaves_only) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(host_pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.tier_ = 0;
            cursor.next_ = diskCommonBegin(*cursor.cache_index_, 0, host_leaves_only);
        }
        if (cursor.next_ == diskCommonEnd(*cursor.cache_index_, cursor.tier_, host_leaves_only)) {
            if (cursor.tier_ == 0 && cursor.cache_index_->slru != nullptr) {
                cursor.tier_ = 1;
                cursor.next_ = diskCommonBegin(*cursor.cache_index_, 1, host_leaves_only);
            }
            if (cursor.next_ == diskCommonEnd(*cursor.cache_index_, cursor.tier_, host_leaves_only)) {
                return std::nullopt;
            }
        }
        return EvictionRank{.slru_tier = cursor.tier_, .epoch = cursor.next_->first.last_access_epoch};
    }

    // Appends every unpinned Host/Disk-common entry at the next (slru_tier,
    // epoch) rank <= max_rank, skipping fully pinned ranks.
    bool NextDiskCommonRank(const BlockPool& host_pool, DiskCommonCursor& cursor, EvictionRank max_rank,
                            std::vector<DiskCommonEntry>& out, bool host_leaves_only) const {
        const auto next_rank = PeekDiskCommonRank(host_pool, cursor, host_leaves_only);
        if (!next_rank || *next_rank > max_rank) {
            return false;
        }
        while (true) {
            auto end = diskCommonEnd(*cursor.cache_index_, cursor.tier_, host_leaves_only);
            if (cursor.next_ == end) {
                if (cursor.tier_ == 0 && cursor.cache_index_->slru != nullptr) {
                    cursor.tier_ = 1;
                    cursor.next_ = diskCommonBegin(*cursor.cache_index_, 1, host_leaves_only);
                    end = diskCommonEnd(*cursor.cache_index_, 1, host_leaves_only);
                }
                if (cursor.next_ == end) {
                    return false;
                }
            }
            const EvictionRank rank{.slru_tier = cursor.tier_, .epoch = cursor.next_->first.last_access_epoch};
            if (rank > max_rank) {
                return false;
            }
            const std::size_t initial_size = out.size();
            while (cursor.next_ != end && cursor.next_->first.last_access_epoch == rank.epoch) {
                const auto current = cursor.next_++;
                const CacheEntry& cache_entry = *current->second;
                if (cache_entry.block_ref.unique()) {
                    out.push_back(DiskCommonEntry{
                        .key = &cache_entry.key,
                        .location = {.lcm_block_id = current->first.lcm_block_id,
                                     .slot_index = current->first.slot_index},
                        .last_access_epoch = rank.epoch,
                        .slru_tier = rank.slru_tier,
                        .logical_block_index = cache_entry.logical_block_index,
                    });
                }
            }
            if (out.size() != initial_size) {
                return true;
            }
        }
    }

    std::optional<std::uint64_t> PeekDiskCommonEpoch(const BlockPool& host_pool, DiskCommonCursor& cursor) const {
        const auto rank = PeekDiskCommonRank(host_pool, cursor, /*host_leaves_only=*/false);
        return rank ? std::optional<std::uint64_t>{rank->epoch} : std::nullopt;
    }

    bool NextDiskCommonEpoch(const BlockPool& host_pool, DiskCommonCursor& cursor, std::uint64_t max_access_epoch,
                             std::vector<DiskCommonEntry>& out) const {
        return NextDiskCommonRank(host_pool, cursor, EvictionRank{.slru_tier = 0, .epoch = max_access_epoch}, out,
                                  /*host_leaves_only=*/false);
    }

    // Visits only Host entries that also exist on Disk, without metadata copies.
    template <typename Visit>
    void ForEachDiskCommonEntryWithBoundary(const BlockPool& host_pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr) {
            return;
        }
        const auto emit = [&](const OrderIndex& order) {
            for (const auto& [key, entry_it] : order) {
                const CacheEntry& entry = *entry_it;
                const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
                visit(entry.key, CacheBlockLocation{.lcm_block_id = key.lcm_block_id, .slot_index = key.slot_index},
                      !entry.block_ref.unique(), node);
            }
        };
        emit(cache_index->disk_common_order);
        if (cache_index->slru != nullptr) [[unlikely]] {
            emit(cache_index->slru->protected_disk_common_order);
        }
    }

    // Visits every indexed slot of one Host LCM parent directly via the flat
    // location table, avoiding RB-tree traversal. Stops early when `visit`
    // returns false.
    template <typename Visit>
    bool ForEachParentEntryWithBoundary(const BlockPool& host_pool, std::int32_t lcm_block_id,
                                        const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(host_pool);
        if (cache_index == nullptr) {
            return true;
        }
        const ConstCacheEntryIterator end_it = cache_index->entries.end();
        return cache_index->by_location.ForEachParentSlice(lcm_block_id, [&](std::int32_t base_slot,
                                                                             const CacheEntryIterator* slice,
                                                                             std::int32_t count) {
            for (std::int32_t k = 0; k < count; ++k) {
                const ConstCacheEntryIterator entry_it = slice[k];
                if (entry_it == end_it) continue;
                // Two-stage prefetch: warm CacheEntry 6 slots ahead and its
                // BoundaryTree::Node 2 slots ahead to hide L3 latency.
                if (k + 6 < count && slice[k + 6] != end_it) {
                    PrefetchObject(*slice[k + 6]);
                }
                if (k + 2 < count && slice[k + 2] != end_it && slice[k + 2]->boundary) {
                    PrefetchObject(slice[k + 2]->boundary.node());
                }
                const BoundaryTree::Node* node = entry_it->boundary ? &entry_it->boundary.node() : nullptr;
                const bool pinned = (node == nullptr || node->PinnedHostEntries() > 0) && !entry_it->block_ref.unique();
                if (!visit(entry_it->key, CacheBlockLocation{.lcm_block_id = lcm_block_id, .slot_index = base_slot + k},
                           pinned, node)) {
                    return false;
                }
            }
            return true;
        });
    }

    // Lightweight traversal yielding residency flags without metadata/session copies.
    template <typename Visit>
    void ForEachEntryResidencyWithBoundary(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
            visit(entry.key, entry.block_ref->Location(),
                  ResidencySnapshot{.present = true,
                                    .pinned = !entry.block_ref.unique(),
                                    .has_disk_peer = entry.disk_peer != nullptr,
                                    .demoted = entry.demoted},
                  node);
        }
    }

    // Visit all entries without ordering or filtering ownership. Borrowed
    // keys and snapshots neither pin blocks nor touch recency. The visitor
    // must not mutate this index or block ownership during traversal.
    template <typename Visit>
    void ForEachEntry(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            visit(entry.key, CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                                 .metadata = metadataOf(entry),
                                                 .pinned = !entry.block_ref.unique(),
                                                 .has_disk_peer = entry.disk_peer != nullptr});
        }
    }

    // Same as ForEachEntry, also passing the entry's bound BoundaryTree node
    // (null if unbound) so callers can inspect tier residency without hashing.
    template <typename Visit>
    void ForEachEntryWithBoundary(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            const BoundaryTree::Node* node = entry.boundary ? &entry.boundary.node() : nullptr;
            visit(entry.key,
                  CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                      .metadata = metadataOf(entry),
                                      .pinned = !entry.block_ref.unique(),
                                      .has_disk_peer = entry.disk_peer != nullptr},
                  node);
        }
    }

    // Same as ForEachEntry, stopping as soon as `visit` returns false.
    template <typename Visit>
    bool ForEachEntryUntil(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return true;
        }
        for (const CacheEntry& entry : cache_index->entries) {
            if (!visit(entry.key, CachedBlockSnapshot{.location = entry.block_ref->Location(),
                                                      .metadata = metadataOf(entry),
                                                      .pinned = !entry.block_ref.unique(),
                                                      .has_disk_peer = entry.disk_peer != nullptr})) {
                return false;
            }
        }
        return true;
    }

    // Maintenance inspection only: borrowing neither pins the block nor
    // changes ownership. The visitor must not mutate this index or its refs.
    template <typename Visit>
    void ForEachBlockRef(const BlockPool& pool, const Visit& visit) const {
        const CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) return;
        for (const CacheEntry& entry : entries->entries) visit(entry.block_ref);
    }

    // Forget reuse metadata, including pinned entries, without revoking their
    // external owners. A caller must first establish which live refs may remain.
    // eraseEntry also unlinks observers, peer indexes and boundary-tree holds.
    void Invalidate(const BlockPool& pool) {
        CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) return;
        while (!entries->entries.empty()) eraseEntry(*entries, entries->entries.begin());
    }

    std::int32_t NumEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        return cache_index == nullptr ? 0 : static_cast<std::int32_t>(cache_index->entries.size());
    }
    // O(1) across all tiers: maintained directly on CacheBlockControl's
    // 1 <-> 2 ownership transitions.
    std::int32_t NumPinnedEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return 0;
        }
#ifndef NDEBUG
        _assert(cache_index->pinned_entries == countPinnedEntriesExact(*cache_index),
                "tracked pinned entry count drifted from the tier's owners");
#endif
        return cache_index->pinned_entries;
    }

    // An upper bound: traversal removes pinned entries lazily, and ownership
    // notifications restore an entry as soon as it becomes unpinned again.
    // This can overestimate eviction capacity, never underestimate it.
    std::size_t PotentiallyEvictableEntries(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return 0;
        }
        return cache_index->available_order.size() +
               (cache_index->slru != nullptr ? cache_index->slru->protected_order.size() : 0);
    }

    // Every unpinned entry of one tier, in no particular order. Callers that
    // only want the oldest few should use NextEvictionEpoch() instead; this is
    // for the ones that genuinely need the whole set. The metadata rides along
    // because recovering it afterwards would cost a lookup per entry.
    std::vector<EvictionCandidate> EvictableCandidates(const BlockPool& pool) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return {};
        }
        std::vector<EvictionCandidate> candidates;
        candidates.reserve(cache_index->entries.size());
        for (const CacheEntry& cache_entry : cache_index->entries) {
            if (cache_entry.block_ref.unique()) {
                candidates.push_back(EvictionCandidate{
                    .location = cache_entry.block_ref->Location(),
                    .metadata = evictionMetadataOf(cache_entry),
                });
            }
        }
        return candidates;
    }

    // Adjust LRU only. Active requests and transfers keep their references;
    // shared or untagged prefixes keep their existing eviction order.
    std::size_t DemoteSession(const BlockPool& pool, const SessionCacheOwner& session) {
        return DemoteSessions(pool, {session.get()});
    }
    std::size_t DemoteSessions(const BlockPool& pool, const std::unordered_set<const SessionCacheTag*>& sessions) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (!cache_index) return 0;
        std::size_t changed = 0;
        for (auto it = cache_index->entries.begin(); it != cache_index->entries.end(); ++it) {
            if (!it->session || !sessions.contains(it->session.get()) || !it->block_ref.unique() ||
                (it->last_access_epoch == 0 && it->slru_tier == 0)) {
                continue;
            }
            touchEntry(*cache_index, *it, 0, SlruTouch::kDemoteToProbationary);
            if (cache_index->boundary_tree) {
                if (auto* sink = cache_index->boundary_tree->PrefixMutations()) {
                    sink->Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kEntryDemote,
                        .tier = cache_index->boundary_entry_kind.tier,
                        .flag = true,
                        .key = it->key,
                    });
                }
            }
            ++changed;
        }
        return changed;
    }

    // Dates key's entry back to `epoch`, never forward, marks it demoted
    // (CachedBlockMetadata::demoted) and forgets its acquisition
    // (CacheCoordinator::DemoteEntries); an entry a session's demotion dated
    // there already is marked too. False when the tier does not cache key, the
    // entry is demoted already or older than `epoch`, or anything holds its
    // block beyond the index and the write_back_holds references of an
    // eviction write-back that publishes into this very entry. A later hit,
    // touch or republication dates it forward again and ends the demotion.
    bool Demote(const BlockPool& pool, const CacheKey& key, std::uint64_t epoch, std::uint32_t write_back_holds) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return false;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it == cache_index->entries.end()) return false;
        const auto cleaning_holds =
            entry_it->cleaning_registration ? entry_it->cleaning_registration.use_count() - 1 : 0;
        if (entry_it->demoted || entry_it->last_access_epoch < epoch ||
            entry_it->block_ref.use_count() > std::uint64_t{1} + write_back_holds + cleaning_holds) {
            return false;
        }
        markDemoted(*cache_index, entry_it, epoch);
        return true;
    }

    // Marks key's entry demoted, as Demote does, when it carries `epoch`
    // already, whatever holds it: an eviction write-back publishes a copy a
    // demotion reached on its way (HostCache::CacheHostBlock).
    void MarkDemoted(const BlockPool& pool, const CacheKey& key, std::uint64_t epoch) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, key);
        if (entry_it != cache_index->entries.end() && entry_it->last_access_epoch == epoch) {
            markDemoted(*cache_index, entry_it, epoch);
        }
    }

    // The key of the entry at `location` when Evict would take it: the index
    // is its block's only owner.
    std::optional<CacheKey> UnpinnedKeyAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return std::nullopt;
        }
        return entry_it->key;
    }

    // The entry at `location` as an epoch traversal reports it
    // (NextEvictionEpoch), when Evict would take it.
    std::optional<EvictionCandidate> UnpinnedCandidateAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return std::nullopt;
        }
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return std::nullopt;
        }
        return EvictionCandidate{.location = location, .metadata = evictionMetadataOf(*entry_it)};
    }

    // Suspends a pinned entry from available_order (mirroring
    // NextEvictionEpoch). Call only when no EvictionCursor over `pool` is live,
    // since suspending extracts the entry's node from available_order.
    void SuspendPinnedAt(const BlockPool& pool, CacheBlockLocation location) const {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return;
        }
        const CacheEntryIterator entry_it = cache_index->by_location.Find(location);
        if (entry_it == cache_index->entries.end() || entry_it->block_ref.unique()) {
            return;
        }
        if (!entry_it->available_order.Suspended()) {
            suspendEntry(*entry_it);
        }
    }

    std::optional<CacheKey> Evict(const BlockPool& pool, CacheBlockLocation location) {
        EvictableEntry evictable = FindEvictable(pool, location);
        if (!evictable) {
            return std::nullopt;
        }
        return Evict(std::move(evictable));
    }

    // I/O invalidation removes discoverability immediately. Existing owners
    // retain the physical block until their operation retires.
    bool Invalidate(const BlockPool& pool, const CacheKey& key) {
        auto* entries = findCacheEntries(pool);
        if (!entries) return false;
        auto entry = findEntry(*entries, key);
        if (entry == entries->entries.end()) return false;
        eraseEntry(*entries, entry);
        return true;
    }

    // The entry at `location` when Evict may take it, located and checked
    // with one lookup; an empty handle when there is none or it is pinned.
    // A caller reads what the entry's eviction records -- key, metadata, the
    // tree node still counting it -- before the entry leaves.
    EvictableEntry FindEvictable(const BlockPool& pool, CacheBlockLocation location) {
        CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return EvictableEntry{};
        }
        const CacheEntryIterator entry_it = findEntry(*cache_index, location);
        if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
            return EvictableEntry{};
        }
        return EvictableEntry{*cache_index, entry_it};
    }

    // Takes the entry `evictable` found out of the index and leaves the
    // handle empty. The returned key owns its bytes. A handle that no longer
    // vouches for its entry aborts instead of throwing: the caller may have
    // recorded this eviction (counters, a write-back member) already, and a
    // throw would leave that record for an entry still indexed.
    CacheKey Evict(EvictableEntry&& evictable) {
        FatalCheck(evictable.cache_index_ != nullptr, "an empty eviction handle has no entry");
        FatalCheck(evictable.cache_index_->membership == evictable.membership_,
                   "an eviction handle outlived a change to its tier");
        const CacheEntry& entry = *evictable.entry_;
        FatalCheck(entry.block_ref.unique(), "an evictable entry stays unpinned until it is evicted");
        CacheKey key = entry.key;
        eraseEntry(*evictable.cache_index_, evictable.entry_);
        evictable.cache_index_ = nullptr;
        return key;
    }

    // A hint for evicting entries of `pool`'s tier later, in three stages,
    // one victim each, issued furthest ahead first so that each stage reads
    // only lines an earlier call prefetched: for `slot`, its slot in the
    // location index; for `entry`, the entry found there; for `removal`, what
    // removing the entry found there touches beyond it -- its key's slot, its
    // block's control, its order nodes, and its boundary-tree node with that
    // node's slot. A null location skips its stage. Changes nothing. Each
    // stage finds its entry afresh and reads only that live entry and what it
    // holds, so an entry evicted in between, or never indexed, is skipped;
    // nothing is kept across calls.
    void PrefetchEvictions(const BlockPool& pool, const CacheBlockLocation* slot, const CacheBlockLocation* entry,
                           const CacheBlockLocation* removal) const noexcept {
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) return;
        if (slot != nullptr) cache_index->by_location.Prefetch(*slot);
        if (entry != nullptr) {
            const ConstCacheEntryIterator entry_it = findEntry(*cache_index, *entry);
            if (entry_it != cache_index->entries.end()) PrefetchObject(*entry_it);
        }
        if (removal == nullptr) return;
        const ConstCacheEntryIterator entry_it = findEntry(*cache_index, *removal);
        if (entry_it == cache_index->entries.end()) return;
        cache_index->by_key.Prefetch(entry_it->key);
        entry_it->block_ref.Prefetch();
        entry_it->available_order.Prefetch();
        entry_it->common_order.Prefetch();
        entry_it->disk_common_order.Prefetch();
        if (cache_index->boundary_tree != nullptr) {
            cache_index->boundary_tree->PrefetchRelease(entry_it->boundary, entry_it->key.content_hash);
        }
    }

    // Moves the entry at `from` onto `to`, a block of the same tier the caller
    // acquired for a copy of the entry's block: a lone request's compaction
    // (LoneRequestAdmission::Compact), which keeps the bucket. The
    // entry keeps its key, epochs, logical block index, boundary kind,
    // session, acquisition and demotion marks, pairing and its hold on the
    // boundary-tree node -- nothing a hash, KV event or checkpoint depends on
    // changes -- and only its block, location and place in the orders
    // follow. It is pinned while the caller's reference to `to` lives; the
    // old block is the caller's to release.
    void Relocate(const BlockPool& pool, CacheBlockLocation from, const CacheBlockRef& to) {
        _assert(to && to.IsOwnedBy(pool), "the destination block must belong to the entry's pool");
        _assert(pool.BoundGroup(to->Location().lcm_block_id) == group_id_,
                "the destination block must belong to the prefix index group");
        CacheEntries* cache_index = findCacheEntries(pool);
        _assert(cache_index != nullptr, "a moved block is indexed on its tier");
        CacheEntryIterator entry_it = findEntry(*cache_index, from);
        _assert(entry_it != cache_index->entries.end(), "a moved block is indexed at its location");
        _assert(findEntry(*cache_index, to->Location()) == cache_index->entries.end(),
                "an entry moves onto an unindexed location");
        _assert(!to.HasPinnedCounterBinding(), "a relocation destination block cannot already be indexed");
        // Counted before the move, so that a throw below cannot leave an
        // eviction handle vouching for a moved entry.
        ++cache_index->membership;
        // The pin watch, if any, follows the block (restored below).
        cache_index->by_location.Set(to->Location(), entry_it);
        entry_it->unique_observer.Reset();
        entry_it->use_observer.Reset();
        entry_it->pin_binding.Reset();
        cache_index->by_location.Erase(from);
        if (entry_it->disk_common_order.Registered() && to->Location().lcm_block_id != from.lcm_block_id) {
            decDiskCommonParent(*cache_index, from.lcm_block_id);
            incDiskCommonParent(*cache_index, to->Location().lcm_block_id);
        }
        entry_it->block_ref = to;
        std::int32_t* parent_pinned_counter = nullptr;
        if (!cache_index->pinned_by_parent.empty()) {
            parent_pinned_counter =
                &cache_index->pinned_by_parent[static_cast<std::size_t>(to->Location().lcm_block_id)];
        }
        entry_it->pin_binding.Bind(entry_it->block_ref, &cache_index->pinned_entries,
                                   entry_it->boundary.HostPinnedCounter(), parent_pinned_counter);
        if (entry_it->checkpoints) {
            entry_it->use_observer.Observe(entry_it->block_ref, recordCheckpointRelease, &*entry_it);
        }
        reorderEntry(*entry_it);
        if (cache_index->slru != nullptr) [[unlikely]] {
            cache_index->slru->OnRelocate(from, *entry_it);
        }
        if (to->Location().lcm_block_id != from.lcm_block_id) {
            uncountInParent(*cache_index, from, entry_it->last_access_epoch);
            countInParent(*cache_index, to->Location(), entry_it->last_access_epoch);
        }
        if (entry_it->available_order.Suspended()) {
            observeAvailableRestore(*entry_it, cache_index->slru != nullptr);
        }
    }

    // True when every occupied child of the LCM parent is an unpinned entry of
    // this index, i.e. evicting the parent loses only reusable cache.
    bool ParentIsFullyEvictable(const BlockPool& pool, std::int32_t lcm_block_id,
                                std::int32_t cache_blocks_per_lcm_block) const {
        if (pool.OccupiedCount(lcm_block_id) == 0) {
            return false;
        }
        const CacheEntries* cache_index = findCacheEntries(pool);
        if (cache_index == nullptr) {
            return false;
        }
        for (std::int32_t slot = 0; slot < cache_blocks_per_lcm_block; ++slot) {
            const CacheBlockLocation location{.lcm_block_id = lcm_block_id, .slot_index = slot};
            if (!pool.IsOccupied(location)) {
                continue;
            }
            ConstCacheEntryIterator entry_it = findEntry(*cache_index, location);
            if (entry_it == cache_index->entries.end() || !entry_it->block_ref.unique()) {
                return false;
            }
        }
        return true;
    }

    // Pins the probed hits: marks them acquired at access_epoch and returns
    // owning references aligned with probe.hits.
    PrefixMatch AcquireMatched(const BlockPool& pool, std::span<const CacheKey> keys, std::int32_t begin_block,
                               const GroupPrefixProbe& probe, std::uint64_t access_epoch,
                               const SessionCacheOwner& session) {
        return AcquireMatchedAndTouch(pool, keys, begin_block, probe, access_epoch, session,
                                      /*refresh_pool=*/nullptr);
    }

    // Pin the matched blocks and refresh any copies in refresh_pool without
    // pinning them. A tracked pair provides the copy directly. Other groups
    // look it up by key, as they do on publication.
    PrefixMatch AcquireMatchedAndTouch(const BlockPool& pool, std::span<const CacheKey> keys, std::int32_t begin_block,
                                       const GroupPrefixProbe& probe, std::uint64_t access_epoch,
                                       const SessionCacheOwner& session, const BlockPool* refresh_pool) {
        _assert(begin_block >= 0 && static_cast<std::size_t>(begin_block) + probe.hits.size() <= keys.size(),
                "matched block range is out of bounds");
        PrefixMatch match;
        match.blocks.resize(probe.hits.size());
        CacheEntries* cache_index = findCacheEntries(pool);
        CacheEntries* refresh = refresh_pool ? findCacheEntries(*refresh_pool) : nullptr;
        const bool paired =
            refresh && cache_index && cache_index->common_source && cache_index->common_peer.entries == refresh;
        for (std::size_t i = 0; i < probe.hits.size(); ++i) {
            if (probe.hits[i] == 0) {
                continue;
            }
            _assert(cache_index != nullptr, "cached pool disappeared between match probe and acquisition");
            CacheEntryIterator entry_it =
                findMatchedEntry(*cache_index, pool, keys[static_cast<std::size_t>(begin_block) + i], probe, i);
            _assert(entry_it != cache_index->entries.end(),
                    "cached block disappeared between match probe and acquisition");
            // The returned RAII owner pins the block. As for Find(), traversal
            // suspends its order node only if it actually reaches this entry.
            match.blocks[i] = entry_it->block_ref;
            if (!entry_it->was_acquired) {
                entry_it->was_acquired = true;
                const std::int32_t btokens = entry_it->boundary ? entry_it->boundary.node().boundary_tokens : 0;
                if (btokens <= 0 || btokens >= cache_index->cleaning_min_tokens) {
                    ++cache_index->qualifying_first_acquires;
                }
            }
            recordCheckpointUse(*entry_it, CheckpointUseEvent::Cause::kAcquire);
            mergeSession(*entry_it, session);
            touchEntry(*cache_index, *entry_it, access_epoch, SlruTouch::kPromote);
            if (paired && entry_it->common_peer) {
                CacheEntry& peer = *entry_it->common_peer;
                mergeSession(peer, session);
                touchEntry(*refresh, peer, std::max(peer.last_access_epoch, access_epoch), SlruTouch::kPromote);
            }
        }
        if (refresh && !paired) {
            TouchExisting(*refresh_pool, keys.subspan(static_cast<std::size_t>(begin_block)), match.blocks,
                          access_epoch, session, /*promote_slru=*/true);
        }
        return match;
    }

    // A committed peer export owns the exact source block when calling this.
    // Publication's TouchExisting is deliberately separate from real reuse.
    void RecordUseExisting(const BlockPool& pool, const CacheKey& key) {
        CacheEntries* entries = findCacheEntries(pool);
        if (!entries) return;
        auto entry = findEntry(*entries, key);
        if (entry != entries->entries.end()) recordCheckpointUse(*entry, CheckpointUseEvent::Cause::kPeerUse);
    }

    // Present source blocks refresh matching entries without pinning or inserting them.
    // Reuse by another or untagged owner also clears exclusivity on this tier.
    // `promote_slru` distinguishes genuine cache hits (which promote Probationary
    // entries to Protected when SLRU is enabled) from publication refreshes.
    void TouchExisting(const BlockPool& pool, std::span<const CacheKey> keys, std::span<const CacheBlockRef> blocks,
                       std::uint64_t access_epoch, const SessionCacheOwner& session, bool promote_slru) {
        _assert(blocks.size() <= keys.size(), "source block span exceeds key span");
        CacheEntries* entries = findCacheEntries(pool);
        if (entries == nullptr) {
            return;
        }
        const SlruTouch slru_action = promote_slru ? SlruTouch::kPromote : SlruTouch::kKeepTier;
        for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (!blocks[i]) {
                continue;
            }
            auto entry = findEntry(*entries, keys[i]);
            if (entry != entries->entries.end()) {
                mergeSession(*entry, session);
                touchEntry(*entries, *entry, std::max(entry->last_access_epoch, access_epoch), slru_action);
            }
        }
    }

    std::vector<CacheBlockLocation> MatchedLocations(const BlockPool& pool, std::span<const CacheKey> keys,
                                                     std::int32_t begin_block, const GroupPrefixProbe& probe) const {
        _assert(begin_block >= 0 && static_cast<std::size_t>(begin_block) + probe.hits.size() <= keys.size(),
                "matched block range is out of bounds");
        std::vector<CacheBlockLocation> locations;
        locations.reserve(static_cast<std::size_t>(std::ranges::count(probe.hits, std::uint8_t{1})));
        const CacheEntries* cache_index = findCacheEntries(pool);
        for (std::size_t i = 0; i < probe.hits.size(); ++i) {
            if (probe.hits[i] == 0) {
                continue;
            }
            _assert(cache_index != nullptr, "cached pool disappeared between match probes");
            const auto entry_it =
                findMatchedEntry(*cache_index, pool, keys[static_cast<std::size_t>(begin_block) + i], probe, i);
            _assert(entry_it != cache_index->entries.end(), "cached block disappeared between match probes");
            locations.push_back(entry_it->block_ref->Location());
        }
        return locations;
    }

private:
    struct CacheEntry {
        explicit CacheEntry(const CacheKey& key) : key{key} {}
        ~CacheEntry() {
            if (ranked_device_member) boundary.node().DetachDeviceMember(block_ref);
        }

        // The entry's key in by_key, fixed for its lifetime.
        const CacheKey key;
        CacheBlockRef block_ref;
        // The entry's claim on the boundary-tree node of its hash, in a bound
        // index (TrackBoundaries): kept next to block_ref so parent scans hit
        // both in the same cache line.
        BoundaryTree::Hold boundary;
        std::uint64_t last_access_epoch{0};
        // Position in the request's logical prefix. Host-only entries may not
        // have a device-table position yet.
        std::int32_t logical_block_index{-1};
        CacheBoundaryKind boundary_kind{CacheBoundaryKind::kChunk};
        // Set only after a successful request admission acquires this entry.
        bool was_acquired{false};
        // See CachedBlockMetadata::demoted.
        bool demoted{false};
        // The registration borrows the block and boundary this entry already owns.
        bool ranked_device_member{false};
        // SLRU segment on tiers with SLRU enabled: 0 = Probationary,
        // 1 = Protected. Fits inside existing alignment padding before max_access_epoch.
        std::uint8_t slru_tier{0};
        // See CachedBlockMetadata::max_access_epoch.
        std::uint64_t max_access_epoch{0};
        SuspendableOrderRegistration available_order;
        OrderRegistration common_order;
        OrderRegistration disk_common_order;
        // Cancel callbacks before either registration or the block is destroyed.
        CacheBlockUniqueObserver unique_observer;
        CheckpointTree* checkpoints{nullptr};
        CacheBlockUniqueObserver use_observer;
        CacheEntry* common_peer{nullptr};
        CacheEntry* disk_peer{nullptr};
        SessionCacheOwner session;
        // Declared after `block_ref` and `boundary` so destruction unbinds
        // pinned counters before either the block or boundary node is released.
        CacheBlockPinnedCounterBinding pin_binding;
        std::shared_ptr<const CleaningRegistration> cleaning_registration;
    };

    static void mergeSession(CacheEntry& entry, const SessionCacheOwner& session) {
        if (entry.session != session) entry.session.reset();
    }

    struct EntryKey {
        const CacheKey& operator()(CacheEntryIterator entry) const noexcept { return entry->key; }
    };

    struct SlruProtectedKey {
        std::uint64_t last_access_epoch{0};
        // Deepest logical block first at equal epoch: known positions (>= 0)
        // map to -position <= 0, unknown (-1) maps to +1.
        std::int32_t neg_logical_block_index{1};
        std::int32_t neg_page_offset{0};
        std::int32_t lcm_block_id{0};
        std::int32_t slot_index{0};

        constexpr auto operator<=>(const SlruProtectedKey&) const noexcept = default;
    };
    using SlruProtectedDemotionMap = std::map<SlruProtectedKey, CacheEntryIterator>;

    // Per-tier SLRU state (allocated only on tiers where SLRU is enabled;
    // null on Device, Disk, and LRU Host tiers for zero LRU overhead).
    struct SlruState {
        SlruState(std::int64_t protected_cap, std::function<bool(std::uint64_t)> reserve_cb, bool track_leaves)
            : track_host_leaves{track_leaves},
              protected_capacity{protected_cap},
              reserve_protected{std::move(reserve_cb)} {
            protected_order.SetSlruHook(this);
        }
        SlruState(const SlruState&) = delete;
        SlruState& operator=(const SlruState&) = delete;

        // Tier-1 order maps (tier-0 lives in CacheEntries::available_order and
        // CacheEntries::disk_common_order). Declared so registrations can move
        // nodes between tier 0 and tier 1 without heap allocation.
        AvailableOrderIndex protected_order;
        OrderIndex protected_disk_common_order;
        // O(log N) Protected victim selection: oldest epoch, deepest block first.
        SlruProtectedDemotionMap protected_demotion_order;
        std::unordered_map<const CacheEntry*, SlruProtectedDemotionMap::node_type> suspended_demotion_nodes;
        // For prefix-closed Host SLRU groups: eligible Host leaves
        // (`children_on_host == 0`) indexed by [slru_tier] in EvictionOrder.
        bool track_host_leaves{false};
        std::array<EvictionOrderMap, 2> host_leaf_order;
        std::unordered_map<const CacheEntry*, std::pair<std::uint8_t, EvictionOrderMap::node_type>>
            suspended_leaf_nodes;
        std::array<EvictionOrderMap, 2> disk_clean_host_leaf_order;
        std::int64_t protected_capacity{0};
        std::int64_t protected_count{0};
        std::uint64_t max_epoch{0};
        std::function<bool(std::uint64_t)> reserve_protected;

        [[gnu::noinline]] void OnRegister(CacheEntryIterator entry_it) {
            CacheEntry& entry = *entry_it;
            max_epoch = std::max(max_epoch, entry.last_access_epoch);
            if (track_host_leaves && entry.boundary && entry.boundary.node().children_on_host == 0) {
                const EvictionOrder order_key = evictionOrder(entry);
                host_leaf_order[0].emplace(order_key, entry_it);
                if (entry.disk_peer != nullptr) {
                    disk_clean_host_leaf_order[0].emplace(order_key, entry_it);
                }
            }
        }

        [[gnu::noinline]] void OnRelocate(CacheBlockLocation from, CacheEntry& entry) {
            const EvictionOrder old_order_key{
                .last_access_epoch = entry.last_access_epoch,
                .lcm_block_id = from.lcm_block_id,
                .slot_index = from.slot_index,
            };
            const EvictionOrder new_order_key = evictionOrder(entry);
            if (entry.slru_tier != 0) {
                const std::int32_t neg_pos = entry.logical_block_index >= 0 ? -entry.logical_block_index : 1;
                const std::int32_t neg_off = entry.key.page_offset >= 0 ? -entry.key.page_offset : 1;
                const SlruProtectedKey old_prot_key{
                    .last_access_epoch = entry.last_access_epoch,
                    .neg_logical_block_index = neg_pos,
                    .neg_page_offset = neg_off,
                    .lcm_block_id = from.lcm_block_id,
                    .slot_index = from.slot_index,
                };
                RekeyProtectedDemotion(entry, old_prot_key, makeSlruProtectedKey(entry));
            }
            if (track_host_leaves && entry.boundary && entry.boundary.node().children_on_host == 0) {
                RekeyHostLeaf(entry, entry.slru_tier, old_order_key, entry.slru_tier, new_order_key);
                if (entry.disk_peer != nullptr) {
                    RekeyDiskCleanHostLeaf(entry.slru_tier, old_order_key, entry.slru_tier, new_order_key);
                }
            }
        }

        [[gnu::noinline]] void OnErase(CacheEntry& entry) {
            if (entry.slru_tier != 0) {
                FatalCheck(protected_count > 0, "SLRU protected count underflowed");
                --protected_count;
                if (entry.available_order.Suspended()) {
                    suspended_demotion_nodes.erase(&entry);
                } else {
                    protected_demotion_order.erase(makeSlruProtectedKey(entry));
                }
            }
            if (track_host_leaves && entry.boundary && entry.boundary.node().children_on_host == 0) {
                if (entry.available_order.Suspended()) {
                    suspended_leaf_nodes.erase(&entry);
                } else {
                    host_leaf_order[entry.slru_tier].erase(evictionOrder(entry));
                }
            }
            entry.slru_tier = 0;
        }

        [[gnu::noinline]] void OnLinkDiskPeer(OrderIndex& tier0_disk_order, CacheEntryIterator host_entry) {
            const EvictionOrder order_key = evictionOrder(*host_entry);
            OrderIndex& target_disk_order = host_entry->slru_tier != 0 ? protected_disk_common_order : tier0_disk_order;
            host_entry->disk_common_order.Insert(target_disk_order, order_key, host_entry);
            if (track_host_leaves && host_entry->boundary && host_entry->boundary.node().children_on_host == 0) {
                disk_clean_host_leaf_order[host_entry->slru_tier].emplace(order_key, host_entry);
            }
        }

        [[gnu::noinline]] void OnEraseDiskPeer(CacheEntry& host_entry) {
            if (track_host_leaves && host_entry.boundary && host_entry.boundary.node().children_on_host == 0) {
                disk_clean_host_leaf_order[host_entry.slru_tier].erase(evictionOrder(host_entry));
            }
        }

        [[gnu::noinline]] void OnSuspend(CacheEntry& entry) {
            if (entry.slru_tier != 0) {
                const auto it = protected_demotion_order.find(makeSlruProtectedKey(entry));
                FatalCheck(it != protected_demotion_order.end(), "suspended Protected entry must be in demotion order");
                auto node = protected_demotion_order.extract(it);
                const bool inserted = suspended_demotion_nodes.emplace(&entry, std::move(node)).second;
                FatalCheck(inserted, "suspended Protected demotion node must be unique");
            }
            if (track_host_leaves && entry.boundary && entry.boundary.node().children_on_host == 0) {
                const std::uint8_t tier = entry.slru_tier;
                auto& leaf_map = host_leaf_order[tier];
                const auto it = leaf_map.find(evictionOrder(entry));
                FatalCheck(it != leaf_map.end(), "suspended Host leaf entry must be in leaf order");
                auto node = leaf_map.extract(it);
                const bool inserted = suspended_leaf_nodes.emplace(&entry, std::pair{tier, std::move(node)}).second;
                FatalCheck(inserted, "suspended Host leaf node must be unique");
            }
        }

        [[gnu::noinline]] void OnResumeNoexcept(CacheEntry& entry) noexcept {
            if (const auto it = suspended_demotion_nodes.find(&entry); it != suspended_demotion_nodes.end()) {
                auto node = std::move(it->second);
                suspended_demotion_nodes.erase(it);
                const auto res = protected_demotion_order.insert(std::move(node));
                FatalCheck(res.inserted, "resumed SLRU Protected demotion node must have a unique key");
            }
            if (const auto it = suspended_leaf_nodes.find(&entry); it != suspended_leaf_nodes.end()) {
                const std::uint8_t tier = it->second.first;
                auto node = std::move(it->second.second);
                suspended_leaf_nodes.erase(it);
                const auto res = host_leaf_order[tier].insert(std::move(node));
                FatalCheck(res.inserted, "resumed SLRU Host leaf node must have a unique key");
            }
        }

        [[gnu::noinline]] void RekeyProtectedDemotion(CacheEntry& entry, const SlruProtectedKey& old_key,
                                                      const SlruProtectedKey& new_key) {
            if (entry.available_order.Suspended()) {
                const auto it = suspended_demotion_nodes.find(&entry);
                FatalCheck(it != suspended_demotion_nodes.end(), "suspended Protected entry must have a demotion node");
                it->second.key() = new_key;
                return;
            }
            const auto it = protected_demotion_order.find(old_key);
            FatalCheck(it != protected_demotion_order.end(), "Protected entry must exist in demotion order");
            auto node = protected_demotion_order.extract(it);
            node.key() = new_key;
            const auto res = protected_demotion_order.insert(std::move(node));
            FatalCheck(res.inserted, "re-keyed Protected demotion node must be unique");
        }

        [[gnu::noinline]] void RekeyHostLeaf(CacheEntry& entry, std::uint8_t old_tier, EvictionOrder old_key,
                                             std::uint8_t new_tier, EvictionOrder new_key) {
            if (entry.available_order.Suspended()) {
                const auto it = suspended_leaf_nodes.find(&entry);
                FatalCheck(it != suspended_leaf_nodes.end(), "suspended Host leaf entry must have a leaf node");
                it->second.first = new_tier;
                it->second.second.key() = new_key;
                return;
            }
            auto& old_map = host_leaf_order[old_tier];
            const auto it = old_map.find(old_key);
            FatalCheck(it != old_map.end(), "Host leaf entry must exist in leaf order");
            auto node = old_map.extract(it);
            node.key() = new_key;
            const auto res = host_leaf_order[new_tier].insert(std::move(node));
            FatalCheck(res.inserted, "re-keyed Host leaf node must be unique");
        }

        [[gnu::noinline]] void RekeyDiskCleanHostLeaf(std::uint8_t old_tier, EvictionOrder old_key,
                                                      std::uint8_t new_tier, EvictionOrder new_key) {
            auto& old_map = disk_clean_host_leaf_order[old_tier];
            const auto it = old_map.find(old_key);
            FatalCheck(it != old_map.end(), "Disk-clean Host leaf entry must exist in leaf order");
            auto node = old_map.extract(it);
            node.key() = new_key;
            const auto res = disk_clean_host_leaf_order[new_tier].insert(std::move(node));
            FatalCheck(res.inserted, "re-keyed Disk-clean Host leaf node must be unique");
        }
    };

    struct CacheEntries {
        CacheEntries(std::int32_t packing, std::int32_t parents, std::int32_t first_parent)
            : by_location{packing, parents, entries.end(), first_parent} {}
        // The entry list allocates from entry_memory, the order indices and
        // lookup tables point into the list, and cursors and common peers
        // point at this object: it never copies or moves.
        CacheEntries(const CacheEntries&) = delete;
        CacheEntries& operator=(const CacheEntries&) = delete;
        CacheEntries(CacheEntries&&) = delete;
        CacheEntries& operator=(CacheEntries&&) = delete;
        // Declared before `entries` so ~CacheEntries() unbinds every entry's
        // pinned_counter_ while `pinned_entries` and `pinned_by_parent` are still alive.
        std::int32_t pinned_entries{0};
        // Minimum boundary tokens for a first acquisition or undemotion on this
        // tier to bump the cleaning wakeup counters below.
        std::int32_t cleaning_min_tokens{0};
        std::vector<std::int32_t> pinned_by_parent;
        // Owns each CacheEntry once. The maps are non-owning secondary indices
        // into stable list nodes. available_order keeps eviction candidates
        // sorted by age; common_order keeps shared keys in source age order.
        // DeviceEvictionPlanner ranks Device entries within one access epoch.
        FixedSlotResource entry_memory{SlotShape::ListNodeOf<CacheEntry>(), 256, std::pmr::new_delete_resource()};
        // Registration destructors erase their nodes, so maps (including
        // slru's protected_order / protected_disk_common_order) outlive entries.
        AvailableOrderIndex available_order;
        OrderIndex common_order;
        OrderIndex disk_common_order;
        std::unique_ptr<SlruState> slru;
        CacheEntryList entries{&entry_memory};
        // Both lookups answer entries.end() for an absent entry.
        FlatPointerIndex<CacheEntryIterator, CacheKey, EntryKey, CacheKeyHash> by_key{entries.end()};
        SegmentedLocationIndex<CacheEntryIterator> by_location;
        // Traversal suspends entries it finds pinned by matched acquisition,
        // Find(), or any other owner.
        // Ownership notifications restore them without changing their age.
        // Only the source keeps the order. Entries in both pools point at
        // each other while their keys coexist; erasing either unlinks them.
        // Keep the pool identity once per tier so an eviction can check
        // pairing without looking up the tier or reading the peer block.
        struct CommonPeer {
            const BlockPool* pool{nullptr};
            CacheEntries* entries{nullptr};
        };
        CommonPeer common_peer;
        CacheEntries* disk_peer{nullptr};
        // Per-LCM-parent count and compact active list of Host entries also present on Disk (Host only).
        static constexpr std::uint32_t kNoParentPos = std::numeric_limits<std::uint32_t>::max();
        std::vector<std::int32_t> disk_common_by_parent;
        std::vector<std::int32_t> disk_common_parents;
        std::vector<std::uint32_t> disk_common_parent_pos;
        // TrackBoundaries: the tree each entry holds a node of, and what an
        // entry of this tier stands for there.
        BoundaryTree* boundary_tree{nullptr};
        BoundaryTree::EntryKind boundary_entry_kind{};
        bool common_source{false};
        bool disk_source{false};
        // Counts the entries that joined, left or moved, so an EvictableEntry
        // can tell that the entry it borrows may be gone or elsewhere.
        std::uint64_t membership{0};
        std::uint64_t qualifying_first_acquires{0};
        std::uint64_t qualifying_undemotions{0};
        // TrackParentEntries: by LCM block id; empty when not tracked.
        std::vector<ParentEntries> parent_entries;
    };

    enum class SlruTouch : std::uint8_t { kKeepTier, kPromote, kDemoteToProbationary };

    template <bool HostLeavesOnly>
    static EvictionOrderMap::const_iterator evictionBegin(const CacheEntries& ci, std::uint8_t tier) {
        if constexpr (HostLeavesOnly) {
            if (ci.slru != nullptr && ci.slru->track_host_leaves) {
                return ci.slru->host_leaf_order[tier].begin();
            }
        }
        return tier == 0 ? ci.available_order.begin() : ci.slru->protected_order.begin();
    }
    template <bool HostLeavesOnly>
    static EvictionOrderMap::const_iterator evictionEnd(const CacheEntries& ci, std::uint8_t tier) {
        if constexpr (HostLeavesOnly) {
            if (ci.slru != nullptr && ci.slru->track_host_leaves) {
                return ci.slru->host_leaf_order[tier].end();
            }
        }
        return tier == 0 ? ci.available_order.end() : ci.slru->protected_order.end();
    }
    template <bool HostLeavesOnly>
    static EvictionOrderMap::const_iterator evictionUpperBound(const CacheEntries& ci, std::uint8_t tier,
                                                               EvictionOrder key) {
        if constexpr (HostLeavesOnly) {
            if (ci.slru != nullptr && ci.slru->track_host_leaves) {
                return ci.slru->host_leaf_order[tier].upper_bound(key);
            }
        }
        return tier == 0 ? ci.available_order.upper_bound(key) : ci.slru->protected_order.upper_bound(key);
    }
    static EvictionOrderMap::const_iterator diskCommonBegin(const CacheEntries& ci, std::uint8_t tier,
                                                            bool host_leaves_only) {
        if (host_leaves_only && ci.slru != nullptr && ci.slru->track_host_leaves) {
            return ci.slru->disk_clean_host_leaf_order[tier].begin();
        }
        return tier == 0 ? ci.disk_common_order.begin() : ci.slru->protected_disk_common_order.begin();
    }
    static EvictionOrderMap::const_iterator diskCommonEnd(const CacheEntries& ci, std::uint8_t tier,
                                                          bool host_leaves_only) {
        if (host_leaves_only && ci.slru != nullptr && ci.slru->track_host_leaves) {
            return ci.slru->disk_clean_host_leaf_order[tier].end();
        }
        return tier == 0 ? ci.disk_common_order.end() : ci.slru->protected_disk_common_order.end();
    }

    template <bool HostLeavesOnly>
    std::optional<EvictionRank> peekEvictionRankImpl(const BlockPool& pool, EvictionCursor& cursor) const {
        if (cursor.cache_index_ == nullptr) {
            cursor.cache_index_ = findCacheEntries(pool);
            if (cursor.cache_index_ == nullptr) {
                return std::nullopt;
            }
            cursor.tier_ = 0;
            cursor.next_ = evictionBegin<HostLeavesOnly>(*cursor.cache_index_, 0);
        }
        if (cursor.next_ == evictionEnd<HostLeavesOnly>(*cursor.cache_index_, cursor.tier_)) {
            if (cursor.tier_ == 0 && cursor.cache_index_->slru != nullptr) [[unlikely]] {
                cursor.tier_ = 1;
                cursor.next_ = evictionBegin<HostLeavesOnly>(*cursor.cache_index_, 1);
                if (cursor.next_ == evictionEnd<HostLeavesOnly>(*cursor.cache_index_, 1)) {
                    return std::nullopt;
                }
            } else {
                return std::nullopt;
            }
        }
        return EvictionRank{.slru_tier = cursor.tier_, .epoch = cursor.next_->first.last_access_epoch};
    }

    template <bool HostLeavesOnly>
    void seekAfterEvictionRankImpl(const BlockPool& pool, EvictionCursor& cursor, EvictionRank rank) const {
        cursor.cache_index_ = findCacheEntries(pool);
        if (cursor.cache_index_ == nullptr) {
            return;
        }
        const EvictionOrder key{
            .last_access_epoch = rank.epoch,
            .lcm_block_id = std::numeric_limits<std::int32_t>::max(),
            .slot_index = std::numeric_limits<std::int32_t>::max(),
        };
        if (rank.slru_tier == 0) {
            cursor.tier_ = 0;
            cursor.next_ = evictionUpperBound<HostLeavesOnly>(*cursor.cache_index_, 0, key);
            if (cursor.next_ == evictionEnd<HostLeavesOnly>(*cursor.cache_index_, 0) &&
                cursor.cache_index_->slru != nullptr) {
                cursor.tier_ = 1;
                cursor.next_ = evictionBegin<HostLeavesOnly>(*cursor.cache_index_, 1);
            }
        } else if (cursor.cache_index_->slru != nullptr) {
            cursor.tier_ = 1;
            cursor.next_ = evictionUpperBound<HostLeavesOnly>(*cursor.cache_index_, 1, key);
        } else {
            cursor.tier_ = 0;
            cursor.next_ = evictionEnd<HostLeavesOnly>(*cursor.cache_index_, 0);
        }
    }

    template <bool HostLeavesOnly>
    bool nextEvictionRankImpl(const BlockPool& pool, EvictionCursor& cursor, EvictionRank max_rank,
                              std::vector<EvictionCandidate>& out) const {
        const auto next_rank = peekEvictionRankImpl<HostLeavesOnly>(pool, cursor);
        if (!next_rank || *next_rank > max_rank) {
            return false;
        }
        while (true) {
            auto end = evictionEnd<HostLeavesOnly>(*cursor.cache_index_, cursor.tier_);
            if (cursor.next_ == end) {
                if (cursor.tier_ == 0 && cursor.cache_index_->slru != nullptr) [[unlikely]] {
                    cursor.tier_ = 1;
                    cursor.next_ = evictionBegin<HostLeavesOnly>(*cursor.cache_index_, 1);
                    end = evictionEnd<HostLeavesOnly>(*cursor.cache_index_, 1);
                }
                if (cursor.next_ == end) {
                    return false;
                }
            }
            const EvictionRank rank{.slru_tier = cursor.tier_, .epoch = cursor.next_->first.last_access_epoch};
            if (rank > max_rank) {
                return false;
            }
            const std::size_t initial_size = out.size();
            while (cursor.next_ != end && cursor.next_->first.last_access_epoch == rank.epoch) {
                const auto current = cursor.next_++;
                CacheEntry& cache_entry = *current->second;
                if (cache_entry.block_ref.unique()) {
                    // The order key holds the entry's location (EvictionOrder),
                    // so the block is read only for its owner count.
                    out.push_back(EvictionCandidate{
                        .location = {.lcm_block_id = current->first.lcm_block_id,
                                     .slot_index = current->first.slot_index},
                        .metadata = evictionMetadataOf(cache_entry),
                    });
                } else {
                    // Keep the node for allocation-free restoration when the
                    // last request/transfer owner releases this block. Ordinary
                    // temporary Find() references need no index maintenance.
                    suspendEntry(cache_entry);
                }
            }
            if (out.size() != initial_size) {
                return true;
            }
        }
    }

    void linkCommonEntry(CacheEntries& cache_index, CacheEntryIterator entry) {
        if (cache_index.common_peer.entries == nullptr) {
            return;
        }
        CacheEntries& peer = *cache_index.common_peer.entries;
        const auto other = findEntry(peer, entry->key);
        if (other == peer.entries.end()) {
            return;
        }
        entry->common_peer = &*other;
        other->common_peer = &*entry;
        CacheEntries& source = cache_index.common_source ? cache_index : peer;
        const auto source_entry = cache_index.common_source ? entry : other;
        source_entry->common_order.Insert(source.common_order, evictionOrder(*source_entry), source_entry);
        // The source side counts the pair in the node.
        source_entry->boundary.SetPaired(true);
    }

    static void incDiskCommonParent(CacheEntries& host, std::int32_t lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        if (host.disk_common_by_parent[idx]++ == 0) {
            host.disk_common_parent_pos[idx] = static_cast<std::uint32_t>(host.disk_common_parents.size());
            host.disk_common_parents.push_back(lcm_id);
        }
    }

    static void decDiskCommonParent(CacheEntries& host, std::int32_t lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        FatalCheck(host.disk_common_by_parent[idx] > 0, "disk-common parent count underflowed");
        if (--host.disk_common_by_parent[idx] == 0) {
            const std::uint32_t pos = host.disk_common_parent_pos[idx];
            if (pos != CacheEntries::kNoParentPos) {
                const std::int32_t last_lcm = host.disk_common_parents.back();
                host.disk_common_parents[pos] = last_lcm;
                host.disk_common_parent_pos[static_cast<std::size_t>(last_lcm)] = pos;
                host.disk_common_parents.pop_back();
                host.disk_common_parent_pos[idx] = CacheEntries::kNoParentPos;
            }
        }
    }

    void linkDiskCommonEntry(CacheEntries& cache_index, CacheEntryIterator entry) {
        if (cache_index.disk_peer == nullptr) {
            return;
        }
        CacheEntries& peer = *cache_index.disk_peer;
        const auto other = findEntry(peer, entry->key);
        if (other == peer.entries.end()) {
            return;
        }
        entry->disk_peer = &*other;
        other->disk_peer = &*entry;
        CacheEntries& host = cache_index.disk_source ? cache_index : peer;
        const auto host_entry = cache_index.disk_source ? entry : other;
        if (host.slru != nullptr) [[unlikely]] {
            host.slru->OnLinkDiskPeer(host.disk_common_order, host_entry);
        } else {
            host_entry->disk_common_order.Insert(host.disk_common_order, evictionOrder(*host_entry), host_entry);
        }
        host_entry->boundary.SetDiskPaired(true);
        incDiskCommonParent(host, host_entry->block_ref->Location().lcm_block_id);
    }

    static std::int32_t countPinnedEntriesExact(const CacheEntries& cache_index) noexcept {
        return static_cast<std::int32_t>(std::ranges::count_if(
            cache_index.entries, [](const CacheEntry& entry) { return entry.block_ref.use_count() > 1; }));
    }

    static void recordCheckpointRelease(void* context) noexcept {
        auto& entry = *static_cast<CacheEntry*>(context);
        entry.checkpoints->Apply({entry.key.content_hash, CheckpointUseEvent::Cause::kLastRelease});
    }
    static void recordCheckpointUse(CacheEntry& entry, CheckpointUseEvent::Cause cause) {
        if (!entry.checkpoints) return;
        entry.checkpoints->Apply({entry.key.content_hash, cause});
        entry.use_observer.Observe(entry.block_ref, recordCheckpointRelease, &entry);
    }

    static void observeAvailableRestore(CacheEntry& entry, bool slru_enabled) noexcept {
        entry.unique_observer.Observe(entry.block_ref, slru_enabled ? restoreAvailableSlru : restoreAvailable, &entry);
    }

    static void suspendEntry(CacheEntry& entry) {
        if (entry.available_order.Suspended()) {
            return;
        }
        SlruState* slru = entry.available_order.SlruHook();
        entry.available_order.Suspend();
        if (slru != nullptr) [[unlikely]] {
            slru->OnSuspend(entry);
        }
        observeAvailableRestore(entry, slru != nullptr);
    }

    static void restoreAvailable(void* context) noexcept {
        auto& entry = *static_cast<CacheEntry*>(context);
        entry.available_order.Resume();
    }

    static void restoreAvailableSlru(void* context) noexcept {
        auto& entry = *static_cast<CacheEntry*>(context);
        entry.available_order.Resume();
        if (SlruState* slru = entry.available_order.SlruHook()) {
            slru->OnResumeNoexcept(entry);
        }
    }

    static CachedBlockMetadata metadataOf(const CacheEntry& cache_entry) noexcept {
        return CachedBlockMetadata{
            .eviction = evictionMetadataOf(cache_entry),
            .max_access_epoch = cache_entry.max_access_epoch,
            .session = cache_entry.session,
            .demoted = cache_entry.demoted,
        };
    }
    static EvictionMetadata evictionMetadataOf(const CacheEntry& cache_entry) noexcept {
        return EvictionMetadata{
            .last_access_epoch = cache_entry.last_access_epoch,
            .logical_block_index = cache_entry.logical_block_index,
            .boundary_kind = cache_entry.boundary_kind,
            .was_acquired = cache_entry.was_acquired,
            .slru_tier = cache_entry.slru_tier,
        };
    }
    static EvictionOrder evictionOrder(const CacheEntry& cache_entry) {
        const CacheBlockLocation location = cache_entry.block_ref->Location();
        return EvictionOrder{
            .last_access_epoch = cache_entry.last_access_epoch,
            .lcm_block_id = location.lcm_block_id,
            .slot_index = location.slot_index,
        };
    }
    static SlruProtectedKey makeSlruProtectedKey(const CacheEntry& cache_entry) {
        const CacheBlockLocation location = cache_entry.block_ref->Location();
        const std::int32_t neg_pos = cache_entry.logical_block_index >= 0 ? -cache_entry.logical_block_index : 1;
        const std::int32_t neg_off = cache_entry.key.page_offset >= 0 ? -cache_entry.key.page_offset : 1;
        return SlruProtectedKey{
            .last_access_epoch = cache_entry.last_access_epoch,
            .neg_logical_block_index = neg_pos,
            .neg_page_offset = neg_off,
            .lcm_block_id = location.lcm_block_id,
            .slot_index = location.slot_index,
        };
    }
    bool demoteOldestProtected(CacheEntries& cache_index, std::uint64_t refresh_epoch) {
        SlruState& slru = *cache_index.slru;
        while (!slru.protected_demotion_order.empty()) {
            const auto it = slru.protected_demotion_order.begin();
            CacheEntryIterator victim = it->second;
            if (!victim->block_ref.unique()) {
                suspendEntry(*victim);
                continue;
            }
            FatalCheck(victim->slru_tier == 1, "SLRU demotion victim must be Protected");
            FatalCheck(slru.protected_count > 0, "SLRU protected count underflowed");
            const std::uint64_t demoted_epoch = std::max(victim->last_access_epoch, refresh_epoch);
            touchEntrySlru(cache_index, *victim, demoted_epoch, SlruTouch::kDemoteToProbationary);
            return true;
        }
        return false;
    }
    // SLRU slow path for touchEntry (isolated so the LRU fast path pays only a
    // single null-pointer check on cache_index.slru).
    [[gnu::noinline]] void touchEntrySlru(CacheEntries& cache_index, CacheEntry& entry, std::uint64_t access_epoch,
                                          SlruTouch slru_touch) {
        SlruState& slru = *cache_index.slru;
        const bool session_demoted = entry.session && entry.session->demoted;
        slru.max_epoch = std::max(slru.max_epoch, access_epoch);
        const std::uint64_t previous_epoch = entry.last_access_epoch;
        const std::uint8_t previous_tier = entry.slru_tier;
        std::uint8_t new_tier = previous_tier;
        if (slru_touch == SlruTouch::kDemoteToProbationary || session_demoted) {
            if (previous_tier != 0) {
                FatalCheck(slru.protected_count > 0, "SLRU protected count underflowed");
                --slru.protected_count;
                new_tier = 0;
            }
        } else if (slru_touch == SlruTouch::kPromote && previous_tier == 0) {
            const std::uint64_t refresh_epoch = std::max({slru.max_epoch, access_epoch, previous_epoch});
            bool reserved = false;
            if (slru.reserve_protected) {
                reserved = slru.reserve_protected(refresh_epoch);
            } else if (slru.protected_capacity > 0) {
                reserved = true;
                while (slru.protected_count >= slru.protected_capacity) {
                    if (!demoteOldestProtected(cache_index, refresh_epoch)) {
                        reserved = false;
                        break;
                    }
                }
            }
            if (reserved) {
                new_tier = 1;
                ++slru.protected_count;
            }
        }
        if (previous_epoch == access_epoch && previous_tier == new_tier) {
            return;
        }
        const EvictionOrder old_order_key = evictionOrder(entry);
        const std::optional<SlruProtectedKey> old_prot_key =
            previous_tier != 0 ? std::optional<SlruProtectedKey>{makeSlruProtectedKey(entry)} : std::nullopt;
        entry.last_access_epoch = access_epoch;
        entry.slru_tier = new_tier;
        const EvictionOrder new_order_key = evictionOrder(entry);
        AvailableOrderIndex& target_avail = new_tier == 0 ? cache_index.available_order : slru.protected_order;
        entry.available_order.MoveTo(target_avail, new_order_key);
        if (entry.ranked_device_member) {
            entry.boundary.node().OnDeviceMemberChange(new_order_key.last_access_epoch,
                                                       {new_order_key.lcm_block_id, new_order_key.slot_index});
        }
        if (entry.common_order.Registered()) {
            entry.common_order.Rekey(new_order_key);
        }
        if (entry.disk_common_order.Registered()) {
            OrderIndex& target_disk = new_tier == 0 ? cache_index.disk_common_order : slru.protected_disk_common_order;
            entry.disk_common_order.MoveTo(target_disk, new_order_key);
        }
        if (previous_tier == 0 && new_tier == 1) {
            const CacheEntryIterator entry_it = cache_index.by_location.Find(entry.block_ref->Location());
            FatalCheck(entry_it != cache_index.entries.end(), "promoted entry must be in location index");
            const SlruProtectedKey new_prot_key = makeSlruProtectedKey(entry);
            if (entry.available_order.Suspended()) {
                const auto [ins_it, inserted] = slru.protected_demotion_order.emplace(new_prot_key, entry_it);
                FatalCheck(inserted, "promoted Protected demotion key must be unique");
                auto node = slru.protected_demotion_order.extract(ins_it);
                const bool stored = slru.suspended_demotion_nodes.emplace(&entry, std::move(node)).second;
                FatalCheck(stored, "suspended Protected demotion node must be unique");
            } else {
                const bool inserted = slru.protected_demotion_order.emplace(new_prot_key, entry_it).second;
                FatalCheck(inserted, "promoted Protected demotion key must be unique");
            }
        } else if (previous_tier == 1 && new_tier == 0) {
            if (entry.available_order.Suspended()) {
                FatalCheck(slru.suspended_demotion_nodes.erase(&entry) == 1,
                           "demoted suspended Protected entry must have a demotion node");
            } else {
                FatalCheck(slru.protected_demotion_order.erase(*old_prot_key) == 1,
                           "demoted Protected entry must exist in demotion order");
            }
        } else if (previous_tier == 1 && new_tier == 1) {
            slru.RekeyProtectedDemotion(entry, *old_prot_key, makeSlruProtectedKey(entry));
        }
        if (slru.track_host_leaves && entry.boundary && entry.boundary.node().children_on_host == 0) {
            slru.RekeyHostLeaf(entry, previous_tier, old_order_key, new_tier, new_order_key);
            if (entry.disk_peer != nullptr) {
                slru.RekeyDiskCleanHostLeaf(previous_tier, old_order_key, new_tier, new_order_key);
            }
        }
        if (previous_epoch != access_epoch) {
            const CacheBlockLocation location = entry.block_ref->Location();
            countInParent(cache_index, location, access_epoch);
            uncountInParent(cache_index, location, previous_epoch);
        }
    }
    // The only writer of last_access_epoch (and SLRU tier transitions): an
    // entry's location changes only in Relocate, re-keyed the same way.
    // Suspended nodes change their key in place; registered nodes use the map's
    // hint or O(log N) insertion.
    // This preserves admission's ordered traversal and early exit. Continued requests can republish
    // under an older epoch, so moving entries to the back of an LRU list
    // would not preserve this order.
    void touchEntry(CacheEntries& cache_index, CacheEntry& entry, std::uint64_t access_epoch, SlruTouch slru_touch) {
        entry.max_access_epoch = std::max(entry.max_access_epoch, access_epoch);
        // A touch ends a demotion; markDemoted marks the entry after its own.
        if (entry.demoted) {
            entry.demoted = false;
            if (access_epoch != 0) {
                const std::int32_t btokens = entry.boundary ? entry.boundary.node().boundary_tokens : 0;
                if (btokens <= 0 || btokens >= cache_index.cleaning_min_tokens) {
                    ++cache_index.qualifying_undemotions;
                }
            }
            if (!(entry.session && entry.session->demoted) && cache_index.boundary_tree) {
                if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                    sink->Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kEntryDemote,
                        .tier = cache_index.boundary_entry_kind.tier,
                        .flag = false,
                        .key = entry.key,
                    });
                }
            }
        }
        if (entry.session && entry.session->demoted) {
            access_epoch = 0;
        }
        if (cache_index.slru != nullptr) [[unlikely]] {
            touchEntrySlru(cache_index, entry, access_epoch, slru_touch);
            return;
        }
        const std::uint64_t previous_epoch = entry.last_access_epoch;
        if (previous_epoch == access_epoch) {
            return;
        }
        entry.last_access_epoch = access_epoch;
        reorderEntry(entry);
        // Counted at the new epoch before leaving the old one, so a touch to a
        // newer epoch never rescans the parent.
        const CacheBlockLocation location = entry.block_ref->Location();
        countInParent(cache_index, location, access_epoch);
        uncountInParent(cache_index, location, previous_epoch);
    }
    // Re-keys the entry's order nodes to its current key: in available_order or, while pinned, in the
    // node kept aside, and in common_order / disk_common_order when this tier keeps them.
    void reorderEntry(CacheEntry& entry) {
        const EvictionOrder key = evictionOrder(entry);
        entry.available_order.Rekey(key);
        if (entry.ranked_device_member) {
            entry.boundary.node().OnDeviceMemberChange(key.last_access_epoch, {key.lcm_block_id, key.slot_index});
        }
        if (entry.common_order.Registered()) entry.common_order.Rekey(key);
        if (entry.disk_common_order.Registered()) entry.disk_common_order.Rekey(key);
    }
    // Demote's and MarkDemoted's common step.
    void markDemoted(CacheEntries& cache_index, CacheEntryIterator entry_it, std::uint64_t epoch) {
        entry_it->was_acquired = false;
        touchEntry(cache_index, *entry_it, epoch, SlruTouch::kDemoteToProbationary);
        entry_it->demoted = true;
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryDemote,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .flag = true,
                    .key = entry_it->key,
                });
            }
        }
    }

    // An entry joined `location`'s parent at `epoch` (ParentEntries).
    static void countInParent(CacheEntries& cache_index, CacheBlockLocation location, std::uint64_t epoch) {
        if (cache_index.parent_entries.empty()) {
            return;
        }
        ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(location.lcm_block_id)];
        if (parent.count++ == 0 || epoch > parent.newest_access_epoch) {
            parent.newest_access_epoch = epoch;
            parent.count_at_newest = 1;
        } else if (epoch == parent.newest_access_epoch) {
            ++parent.count_at_newest;
        }
    }
    // An entry left `location`'s parent, or the epoch it was counted at; the
    // location index no longer shows it there at that epoch. When the last
    // entry at the newest epoch leaves, the parent's children are rescanned.
    static void uncountInParent(CacheEntries& cache_index, CacheBlockLocation location, std::uint64_t epoch) {
        if (cache_index.parent_entries.empty()) {
            return;
        }
        ParentEntries& parent = cache_index.parent_entries[static_cast<std::size_t>(location.lcm_block_id)];
        if (--parent.count == 0) {
            parent = ParentEntries{};
            return;
        }
        if (epoch != parent.newest_access_epoch || --parent.count_at_newest > 0) {
            return;
        }
        parent.newest_access_epoch = 0;
        for (std::int32_t slot = 0; slot < cache_index.by_location.Packing(); ++slot) {
            const auto entry_it =
                cache_index.by_location.Find({.lcm_block_id = location.lcm_block_id, .slot_index = slot});
            if (entry_it == cache_index.entries.end()) {
                continue;
            }
            if (parent.count_at_newest == 0 || entry_it->last_access_epoch > parent.newest_access_epoch) {
                parent.newest_access_epoch = entry_it->last_access_epoch;
                parent.count_at_newest = 1;
            } else if (entry_it->last_access_epoch == parent.newest_access_epoch) {
                ++parent.count_at_newest;
            }
        }
    }

    CacheEntries& cacheEntries(const BlockPool& pool) {
        if (CacheEntries* cache_index = findCacheEntries(pool)) {
            return *cache_index;
        }
        const BlockPool::LocationParentRange parents = pool.LocationParents(group_id_);
        auto entries = std::make_unique<CacheEntries>(pool.LocationSlotCount(group_id_), parents.count, parents.first);
        return *cache_entries_by_pool_.emplace_back(&pool, std::move(entries)).second;
    }
    CacheEntries* findCacheEntries(const BlockPool& pool) {
        for (const auto& [owner, cache_index] : cache_entries_by_pool_) {
            if (owner == &pool) {
                return cache_index.get();
            }
        }
        return nullptr;
    }
    const CacheEntries* findCacheEntries(const BlockPool& pool) const {
        for (const auto& [owner, cache_index] : cache_entries_by_pool_) {
            if (owner == &pool) {
                return cache_index.get();
            }
        }
        return nullptr;
    }
    void validateKey(const CacheKey& key) const {
        _assert(key.group_id == group_id_, "cache key group does not match index");
        _assert(!key.content_hash.empty(), "cache key content hash must not be empty");
    }
    CacheEntryIterator findMatchedEntry(const CacheEntries& entries, const BlockPool& pool, const CacheKey& key,
                                        const GroupPrefixProbe& probe, std::size_t offset) const {
        validateKey(key);
        if (probe.location_pool == &pool && offset < probe.locations.size() &&
            probe.locations[offset].lcm_block_id > 0) {
            const auto entry = entries.by_location.Find(probe.locations[offset]);
            if (entry != entries.entries.end() && entry->key == key) return entry;
        }
        return entries.by_key.Find(key);
    }
    // An absent entry is entries.end().
    CacheEntryIterator findEntry(CacheEntries& cache_index, const CacheKey& key) {
        validateKey(key);
        return cache_index.by_key.Find(key);
    }
    CacheEntryIterator findEntry(CacheEntries& cache_index, CacheBlockLocation location) {
        return cache_index.by_location.Find(location);
    }
    ConstCacheEntryIterator findEntry(const CacheEntries& cache_index, const CacheKey& key) const {
        validateKey(key);
        return cache_index.by_key.Find(key);
    }
    ConstCacheEntryIterator findEntry(const CacheEntries& cache_index, CacheBlockLocation location) const {
        return cache_index.by_location.Find(location);
    }
    void eraseEntry(CacheEntries& cache_index, CacheEntryIterator entry_it) {
        if (cache_index.boundary_tree) {
            if (auto* sink = cache_index.boundary_tree->PrefixMutations()) {
                sink->Emit(PrefixMutationEvent{
                    .kind = PrefixMutationKind::kEntryErase,
                    .tier = cache_index.boundary_entry_kind.tier,
                    .key = entry_it->key,
                });
            }
        }
        if (CacheEntry* peer = entry_it->common_peer) {
            CacheEntry& source_entry = cache_index.common_source ? *entry_it : *peer;
            source_entry.common_order.Reset();
            source_entry.boundary.SetPaired(false);
            peer->common_peer = nullptr;
        }
        if (CacheEntry* peer = entry_it->disk_peer) {
            CacheEntries& host = cache_index.disk_source ? cache_index : *cache_index.disk_peer;
            CacheEntry& host_entry = cache_index.disk_source ? *entry_it : *peer;
            if (host.slru != nullptr) [[unlikely]] {
                host.slru->OnEraseDiskPeer(host_entry);
            }
            host_entry.disk_common_order.Reset();
            host_entry.boundary.SetDiskPaired(false);
            decDiskCommonParent(host, host_entry.block_ref->Location().lcm_block_id);
            peer->disk_peer = nullptr;
            entry_it->disk_peer = nullptr;
        }
        if (cache_index.slru != nullptr) [[unlikely]] {
            cache_index.slru->OnErase(*entry_it);
        }
        entry_it->unique_observer.Reset();
        entry_it->pin_binding.Reset();
        FatalCheck(cache_index.by_key.ExtractObject(entry_it->key, *entry_it) == entry_it,
                   "an indexed cache entry keeps its key");
        const CacheBlockLocation location = entry_it->block_ref->Location();
        cache_index.by_location.Erase(location);
        uncountInParent(cache_index, location, entry_it->last_access_epoch);
        cache_index.entries.erase(entry_it);
        ++cache_index.membership;
    }

    std::uint32_t group_id_;
    // One per pool this index serves (the coordinator's Device and Host
    // tiers): scanning these few addresses costs less than hashing one on
    // every lookup. Each CacheEntries keeps its address: cursors and peers
    // point at it.
    std::vector<std::pair<const BlockPool*, std::unique_ptr<CacheEntries>>> cache_entries_by_pool_;
};

}  // namespace tokenspeed
