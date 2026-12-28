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

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/eviction_policy.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/shared_l2_pool.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "scheduler/types.h"

namespace tokenspeed {
namespace test {
namespace {

constexpr std::uint32_t kFullGroup = 0;
constexpr std::int32_t kPageTokens = 4;

CacheKey KeyOf(const std::string& hash, std::uint32_t group_id = kFullGroup, std::int32_t page_offset = 0) {
    return CacheKey{.group_id = group_id, .content_hash = ContentHash{hash}, .page_offset = page_offset};
}

std::vector<std::int32_t> TokenRun(std::int32_t count, std::int32_t start) {
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(count));
    std::iota(tokens.begin(), tokens.end(), start);
    return tokens;
}

std::vector<std::string> HashPages(std::span<const std::int32_t> tokens) {
    std::vector<std::string> hashes;
    ContentHash prior;
    for (std::size_t pos = 0; pos + kPageTokens <= tokens.size(); pos += kPageTokens) {
        prior = HashPrefixPage(tokens.subspan(pos, kPageTokens), prior);
        hashes.push_back(prior.ToString());
    }
    return hashes;
}

std::vector<CacheKey> FullKeys(std::span<const std::string> hashes, std::uint32_t group_id = kFullGroup) {
    std::vector<CacheKey> keys;
    keys.reserve(hashes.size());
    for (const std::string& hash : hashes) {
        keys.push_back(KeyOf(hash, group_id));
    }
    return keys;
}

std::vector<CacheBlockLocation> DrainEvictionOrder(const PrefixCacheIndex& index, const BlockPool& pool) {
    std::vector<CacheBlockLocation> order;
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    const PrefixCacheIndex::EvictionRank kMaxRank{
        .slru_tier = 1,
        .epoch = std::numeric_limits<std::uint64_t>::max(),
    };
    while (index.NextEvictionRank(pool, cursor, kMaxRank, batch)) {
        for (const auto& candidate : batch) {
            order.push_back(candidate.location);
        }
        batch.clear();
    }
    return order;
}

CacheBlockLocation InsertEntry(PrefixCacheIndex& index, BlockPool& pool, const std::string& name, std::uint64_t epoch,
                               std::int32_t logical_block_index = -1) {
    CacheBlockRef ref = pool.AcquireBlock(kFullGroup);
    EXPECT_TRUE(ref);
    const CacheBlockLocation loc = ref->Location();
    index.Register(pool, ref, KeyOf(name), epoch, logical_block_index, CacheBoundaryKind::kChunk,
                   /*newly_cached=*/nullptr, /*session=*/nullptr);
    return loc;
}

SchedulerConfig BasePureKvConfig() {
    SchedulerConfig cfg;
    cfg.prefix_granularity = kPageTokens;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.device_allocator.total_pages = 17;
    cfg.host_allocator.total_pages = 17;
    cfg.snapshot_allocator.total_pages = 1;
    CacheGroupConfig group;
    group.group_id = "kv";
    group.block_granularity = kPageTokens;
    group.total_pages = 17;
    group.cache_blocks_per_lcm_block = 1;
    group.attn_kind = AttnKind::kFull;
    group.shard_count = 1;
    cfg.cache_groups = {std::move(group)};
    cfg.host_group_packing = {1};
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.host_store_hold_max_plans = 0;
    cfg.host_store_hold_max_blocks = 0;
    return cfg;
}

void PublishAndWriteThroughToHost(CacheCoordinator& coordinator, TierTransferManager& transfers,
                                  std::span<const std::string> hashes) {
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    const std::int32_t total_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
    const auto probe = coordinator.Prober().ProbePrefix(hashes);
    const std::int32_t hit_tokens = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    const std::int32_t missing_tokens = total_tokens - hit_tokens;
    auto admission = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                  GroupDemand{.extent = DenseGrowth{missing_tokens}});
    ASSERT_TRUE(admission.has_value());
    if (missing_tokens > 0) {
        const std::int32_t first_new_page = hit_tokens / kPageTokens;
        CacheCompletedBlocksForTest(coordinator, tables, hashes, admission->access_epoch, first_new_page, total_tokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
    }
    if (const auto wb = transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication)) {
        transfers.CompleteWriteBack(wb->op_id);
    }
    coordinator.Free(tables);
}

void WriteBackDrain(TierTransferManager& transfers) {
    if (const auto wb = transfers.StartEvictionStores()) {
        transfers.CompleteWriteBack(wb->op_id);
    }
}

void AssertHostPrefixClosure(const CacheCoordinator& coordinator, const BlockPool& host_pool) {
    const PrefixCacheIndex& index = coordinator.GroupPrefixIndex(0);
    index.ForEachEntryWithBoundary(
        host_pool, [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot&, const BoundaryTree::Node* node) {
            ASSERT_NE(node, nullptr);
            if (node->parent != nullptr) {
                EXPECT_TRUE(node->parent->OnHost()) << "Host child " << node->hash.ToString()
                                                    << " outlived its Host parent " << node->parent->hash.ToString();
            }
        });
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST(SlruConfigValidation, AcceptsPureKvWithHostAndRejectsInvalidCombinations) {
    // Pure-KV with write-through Host L2.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        EXPECT_NO_THROW(cfg.Validate());
        EXPECT_EQ(cfg.ResolveEvictionConfig().policy, PrefixCacheEvictionConfig::Policy::kSlru);
    }
    // Pure-KV with write-back Host L2.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        EXPECT_NO_THROW(cfg.Validate());
    }
    // Rejects disabled prefix cache.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.disable_prefix_cache = true;
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects missing Host L2 pool.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_allocator.total_pages = 1;
        cfg.host_group_packing.clear();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kUnspecified;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects disabled L2 cache.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.disable_l2_cache = true;
        cfg.host_group_packing.clear();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kUnspecified;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects GDS cost supplied with SLRU.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.prefix_cache_gds_prefill_cost = std::array<double, 2>{1.0, 0.0};
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects tail-checkpoints-first with SLRU.
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.host_store_hold_max_plans.reset();
        cfg.host_store_hold_max_blocks.reset();
        cfg.evict_host_tail_checkpoints_first = true;
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects shared_l2_config on a client rank (SLRU must be set on the owner).
    {
        SchedulerConfig cfg = BasePureKvConfig();
        cfg.prefix_cache_evict_policy = "slru";
        cfg.shared_l2_config = SharedL2Config{.max_writes_in_flight = 4, .max_keys_per_write = 64};
        EXPECT_THROW(cfg.Validate(), std::invalid_argument);
    }
    // Rejects SharedL2Pool with GDS, accepts SLRU.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    EXPECT_THROW(SharedL2Pool(specs, kPageTokens, {1}, 8, 0, 0, 0, PrefixCacheEvictionConfig::Gds({1.0, 0.0})),
                 std::invalid_argument);
    EXPECT_NO_THROW(SharedL2Pool(specs, kPageTokens, {1}, 8, 0, 0, 0, PrefixCacheEvictionConfig::Slru()));
}

TEST(SlruPrefixIndex, NewEntriesStartProbationaryAndHitPromotesToProtected) {
    static_assert(sizeof(PrefixCacheIndex::EvictionMetadata) == 24);
    BlockPool pool(4, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/3);

    const CacheBlockLocation a = InsertEntry(index, pool, "a", 10, 0);
    const CacheBlockLocation b = InsertEntry(index, pool, "b", 20, 1);
    const CacheBlockLocation c = InsertEntry(index, pool, "c", 30, 2);
    EXPECT_EQ(index.SlruProtectedCount(pool), 0);
    EXPECT_EQ(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier, 0u);

    // Re-registering an existing entry refreshes epoch without promoting.
    {
        CacheBlockRef dup = pool.AcquireBlock(kFullGroup);
        index.Register(pool, dup, KeyOf("a"), 15, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
        EXPECT_EQ(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier, 0u);
        EXPECT_EQ(index.SlruProtectedCount(pool), 0);
    }
    // Non-promoting TouchExisting keeps entry in Probationary.
    {
        const CacheKey key = KeyOf("b");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 25, nullptr, /*promote_slru=*/false);
        EXPECT_EQ(index.Inspect(pool, key)->metadata.eviction.slru_tier, 0u);
    }
    // Promoting TouchExisting moves "a" to Protected even though it is older than "c".
    {
        const CacheKey key = KeyOf("a");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 18, nullptr, /*promote_slru=*/true);
        EXPECT_EQ(index.Inspect(pool, key)->metadata.eviction.slru_tier, 1u);
        EXPECT_EQ(index.SlruProtectedCount(pool), 1);
    }
    // Eviction order sweeps Probationary ("b"@25, "c"@30) before Protected ("a"@18).
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{b, c, a}));
}

TEST(SlruPrefixIndex, ProtectedCapDemotesOldestToProbationaryMruAndAgesOutSmoothly) {
    BlockPool pool(6, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/3);

    const CacheBlockLocation a = InsertEntry(index, pool, "a", 1, 0);
    const CacheBlockLocation b = InsertEntry(index, pool, "b", 2, 0);
    const CacheBlockLocation c = InsertEntry(index, pool, "c", 3, 0);
    const CacheBlockLocation d = InsertEntry(index, pool, "d", 40, 0);
    const CacheBlockLocation e = InsertEntry(index, pool, "e", 50, 0);
    const CacheBlockLocation f = InsertEntry(index, pool, "f", 55, 0);

    const auto hit = [&](const std::string& name, std::uint64_t epoch) {
        const CacheKey key = KeyOf(name);
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, epoch, nullptr, /*promote_slru=*/true);
    };
    hit("a", 10);
    hit("b", 20);
    hit("c", 30);
    EXPECT_EQ(index.SlruProtectedCount(pool), 3);

    // Promoting "f" at epoch 60 exceeds cap=3 -> oldest Protected "a" demotes to
    // Probationary at MRU epoch 60 (NOT instantly evicted ahead of older d@40, e@50).
    hit("f", 60);
    EXPECT_EQ(index.SlruProtectedCount(pool), 3);
    EXPECT_EQ(index.Inspect(pool, KeyOf("a"))->metadata.eviction.slru_tier, 0u);
    EXPECT_EQ(index.Inspect(pool, KeyOf("a"))->metadata.eviction.last_access_epoch, 60u);
    EXPECT_EQ(index.Inspect(pool, KeyOf("f"))->metadata.eviction.slru_tier, 1u);

    // Probationary: d@40, e@50, a@60; then Protected: b@20, c@30, f@60.
    EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{d, e, a, b, c, f}));
}

TEST(SlruPrefixIndex, EdgeCapacitiesPinnedEntriesAndCleanupMaintainInvariants) {
    // Cap == 0 (e.g., 1-block pool with floor(1 * 3 / 4) == 0): never promotes.
    {
        BlockPool pool(1, {1});
        PrefixCacheIndex index(kFullGroup);
        index.EnableSlru(pool, /*protected_capacity=*/0);
        InsertEntry(index, pool, "only", 1, 0);
        const CacheKey key = KeyOf("only");
        const CacheBlockRef ref = index.Find(pool, key);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&ref, 1}, 10, nullptr, /*promote_slru=*/true);
        EXPECT_EQ(index.SlruProtectedCount(pool), 0);
        EXPECT_EQ(index.Inspect(pool, key)->metadata.eviction.slru_tier, 0u);
    }

    // Cap == 1 with pinned+suspended Protected entry: cap is strictly respected
    // and releasing the pin restores eviction order cleanly.
    {
        BlockPool pool(2, {1});
        PrefixCacheIndex index(kFullGroup);
        index.EnableSlru(pool, /*protected_capacity=*/1);
        const CacheBlockLocation a = InsertEntry(index, pool, "a", 1, 0);
        const CacheBlockLocation b = InsertEntry(index, pool, "b", 2, 0);

        CacheBlockRef pin_a = index.Find(pool, KeyOf("a"));
        const CacheKey key_a = KeyOf("a");
        index.TouchExisting(pool, std::span{&key_a, 1}, std::span{&pin_a, 1}, 10, nullptr, /*promote_slru=*/true);
        EXPECT_EQ(index.SlruProtectedCount(pool), 1);

        // Traversal discovers pin_a and suspends its available_order node.
        EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{b}));

        // All Protected entries are pinned & suspended: promoting "b" refuses to
        // exceed cap=1 and leaves "b" Probationary.
        const CacheKey key_b = KeyOf("b");
        {
            const CacheBlockRef ref_b = index.Find(pool, key_b);
            index.TouchExisting(pool, std::span{&key_b, 1}, std::span{&ref_b, 1}, 20, nullptr, /*promote_slru=*/true);
        }
        EXPECT_EQ(index.SlruProtectedCount(pool), 1);
        EXPECT_EQ(index.Inspect(pool, key_b)->metadata.eviction.slru_tier, 0u);

        // Release pin_a -> "a" resumes into available_order in Protected tier.
        pin_a.reset();
        EXPECT_EQ(DrainEvictionOrder(index, pool), (std::vector<CacheBlockLocation>{b, a}));

        // Explicit Demote clears Protected tier & count.
        EXPECT_TRUE(index.Demote(pool, key_a, /*epoch=*/0, /*write_back_holds=*/0));
        EXPECT_EQ(index.SlruProtectedCount(pool), 0);
        EXPECT_EQ(index.Inspect(pool, key_a)->metadata.eviction.slru_tier, 0u);

        // Promote again, then test Evict and Invalidate.
        {
            const CacheBlockRef ref_a = index.Find(pool, key_a);
            index.TouchExisting(pool, std::span{&key_a, 1}, std::span{&ref_a, 1}, 30, nullptr, /*promote_slru=*/true);
        }
        EXPECT_EQ(index.SlruProtectedCount(pool), 1);
        EXPECT_TRUE(index.Evict(pool, a).has_value());
        EXPECT_EQ(index.SlruProtectedCount(pool), 0);

        {
            const CacheBlockRef ref_b = index.Find(pool, key_b);
            index.TouchExisting(pool, std::span{&key_b, 1}, std::span{&ref_b, 1}, 40, nullptr, /*promote_slru=*/true);
        }
        EXPECT_EQ(index.SlruProtectedCount(pool), 1);
        index.Invalidate(pool);
        EXPECT_EQ(index.SlruProtectedCount(pool), 0);
        EXPECT_EQ(index.NumEntries(pool), 0);
    }
}

TEST(SlruHostCache, DeviceStaysPureLruWhileHostRunsSlru) {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(2, {1});
    BlockPool host_pool(4, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    EXPECT_FALSE(coordinator.GroupPrefixIndex(0).SlruEnabled(device_pool));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).SlruEnabled(host_pool));

    TierTransferManager transfers{coordinator};
    const auto p1 = HashPages(TokenRun(kPageTokens, 100));
    const auto p2 = HashPages(TokenRun(kPageTokens, 200));
    const auto p3 = HashPages(TokenRun(kPageTokens, 300));
    const auto p4 = HashPages(TokenRun(kPageTokens, 400));
    const auto p5 = HashPages(TokenRun(kPageTokens, 500));

    // Write p1, hit p1 (promotes p1 on Host L2; Device stays pure LRU), then write p2.
    PublishAndWriteThroughToHost(coordinator, transfers, p1);
    PublishAndWriteThroughToHost(coordinator, transfers, p1);  // Device hit refreshes & promotes Host copy!
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), 1);

    PublishAndWriteThroughToHost(coordinator, transfers, p2);
    // On Device (capacity 2, pure LRU): p1 is older than p2, so p3 evicts p1 from Device!
    PublishAndWriteThroughToHost(coordinator, transfers, p3);
    EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p1[0])));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p2[0])));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(device_pool, KeyOf(p3[0])));

    // Meanwhile on Host (capacity 4, SLRU): p1 is Protected, p2/p3/p4 are Probationary.
    // Writing p4 fills Host (4/4); writing p5 must evict Probationary p2 — NOT Protected p1!
    PublishAndWriteThroughToHost(coordinator, transfers, p4);
    PublishAndWriteThroughToHost(coordinator, transfers, p5);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p1[0])));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p2[0])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p5[0])));
}

TEST(SlruHostCache, WriteThroughPreservesStrictPrefixClosureAndDeepestFirstTieBreak) {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {1});
    BlockPool host_pool(5, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coordinator};

    // Publish 4-page chain P0 -> P1 -> P2 -> P3 (ascending epochs in Probationary)
    // plus a 1-page chain Q0 (newer epoch in Probationary). Host is full (5/5).
    const auto p_hashes = HashPages(TokenRun(4 * kPageTokens, 1000));
    const auto q_hashes = HashPages(TokenRun(kPageTokens, 2000));
    PublishAndWriteThroughToHost(coordinator, transfers, p_hashes);
    PublishAndWriteThroughToHost(coordinator, transfers, q_hashes);
    ASSERT_EQ(coordinator.Host().NumHostCachedBlocks(), 5);

    // Acquiring 2 blocks must evict leaf-to-root (P3, then P2), keeping P0 -> P1 intact!
    const std::vector<std::uint32_t> two_groups{0, 0};
    const std::vector<std::int32_t> two_buckets{0, 0};
    auto batch = coordinator.Host().AcquireHostBlocks(two_groups, two_buckets);
    ASSERT_EQ(batch.stats.allocated, 2u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1])));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[3])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    batch.blocks.clear();

    // Re-publish P2 to Host (clear Device so P2 is freshly published and streamed),
    // then pin P2 on Host: P0 and P1 must NEVER be evicted while P2 is pinned!
    ASSERT_TRUE(coordinator.ClearDeviceCache());
    const auto p3_prefix = std::span<const std::string>{p_hashes}.first(3);
    PublishAndWriteThroughToHost(coordinator, transfers, p3_prefix);
    ASSERT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    CacheBlockRef pin_p2 = coordinator.Store().AcquireHostCachedBlock(KeyOf(p_hashes[2]));
    ASSERT_TRUE(pin_p2);

    // Ask for 3 blocks: only 1 empty + Q0 (1 evictable) = 2 blocks can be
    // allocated; P0, P1, P2 must all remain resident because P2 is pinned.
    const std::vector<std::uint32_t> three_groups{0, 0, 0};
    const std::vector<std::int32_t> three_buckets{0, 0, 0};
    auto partial = coordinator.Host().AcquireHostBlocks(three_groups, three_buckets);
    EXPECT_EQ(partial.stats.allocated, 2u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[2])));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    pin_p2.reset();
    partial.blocks.clear();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(SlruHostCache, EqualEpochWriteBackEvictsDeeperOneShotTailLeavesBeforeShorterRoots) {
    // Two independent Probationary chains written back with the SAME Device access
    // epoch: chain_long (3 pages, leaf at 12 tokens) and chain_short (1 page, leaf
    // at 4 tokens). Under SLRU, equal-epoch tie-break evicts the deeper leaf first.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {1});
    BlockPool host_pool(4, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/true,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto long_hashes = HashPages(TokenRun(3 * kPageTokens, 100));
    const auto short_hashes = HashPages(TokenRun(kPageTokens, 200));
    // Link both chains in BoundaryTree and place their Host entries at the same epoch.
    const auto long_tokens = TokenRun(3 * kPageTokens, 100);
    const auto short_tokens = TokenRun(kPageTokens, 200);
    std::vector<BlockTable> t_long(1), t_short(1);
    ASSERT_TRUE(AdmitForTest(coordinator, t_long, 3 * kPageTokens).has_value());
    ASSERT_TRUE(AdmitForTest(coordinator, t_short, kPageTokens).has_value());
    CacheCompletedBlocksForTest(coordinator, t_long, long_hashes, /*access_epoch=*/10, 0, 3 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false, false);
    CacheCompletedBlocksForTest(coordinator, t_short, short_hashes, /*access_epoch=*/10, 0, kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false, false);
    coordinator.Free(t_long);
    coordinator.Free(t_short);
    EXPECT_TRUE(coordinator.ClearDeviceCache());

    const auto place_chain = [&](std::span<const std::string> hashes) {
        for (std::size_t i = 0; i < hashes.size(); ++i) {
            CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
            ASSERT_TRUE(blk);
            PrefixCacheIndex::CachedBlockMetadata meta;
            meta.eviction.last_access_epoch = 10;
            meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
            meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
            meta.max_access_epoch = 10;
            coordinator.Host().CacheHostBlock(blk, KeyOf(hashes[i]), meta);
        }
    };
    // Re-link chains before placing on Host (ClearDeviceCache dropped unheld nodes).
    const CompletedPages long_pub{.tokens = long_tokens,
                                  .prefix_hashes = long_hashes,
                                  .first_new_prefix_page = 0,
                                  .boundary_kind = CacheBoundaryKind::kEndpoint};
    const CompletedPages short_pub{.tokens = short_tokens,
                                   .prefix_hashes = short_hashes,
                                   .first_new_prefix_page = 0,
                                   .boundary_kind = CacheBoundaryKind::kEndpoint};
    auto hold_long = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(long_pub);
    auto hold_short = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(short_pub);
    place_chain(long_hashes);
    place_chain(short_hashes);
    hold_long.reset();
    hold_short.reset();

    // Acquire 1 segment row via AcquireHostSegments: must evict long_hashes[2]
    // (deepest leaf at 12 tokens), keeping short_hashes[0] (root at 4 tokens)!
    const std::vector<std::uint32_t> seg_groups{0};
    const std::vector<std::int32_t> seg_buckets{0};
    const std::vector<HostCache::HostSegmentRows> segs{{.first_row = 0, .past_end_row = 1}};
    auto placed = coordinator.Host().AcquireHostSegments(seg_groups, seg_buckets, segs);
    ASSERT_EQ(placed.stats.allocated, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[2])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[1])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(long_hashes[0])));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(short_hashes[0])));
    AssertHostPrefixClosure(coordinator, host_pool);
    placed.blocks.clear();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(SlruHostCache, MinimizeNeverRestoresChildWhoseParentStayedEvicted) {
    // Host packing = 2 (2 blocks per LCM parent), 2 LCM parents = 4 blocks total.
    // Chain P0 -> P1 occupies parent 1 (slots 0, 1); Q0 -> Q1 occupies parent 2.
    // Request 1 whole empty parent via a second group (packing = 1):
    // Evicting P1 + P0 empties parent 1; Minimize must NOT restore P1 without P0.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kPageTokens},
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(8, {2, 1});
    BlockPool host_pool(2, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto p_tokens = TokenRun(2 * kPageTokens, 100);
    const auto q_tokens = TokenRun(2 * kPageTokens, 200);
    const auto p_hashes = HashPages(p_tokens);
    const auto q_hashes = HashPages(q_tokens);
    const CompletedPages p_pub{.tokens = p_tokens, .prefix_hashes = p_hashes, .first_new_prefix_page = 0};
    const CompletedPages q_pub{.tokens = q_tokens, .prefix_hashes = q_hashes, .first_new_prefix_page = 0};
    auto hp = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(p_pub);
    auto hq = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(q_pub);
    for (int i = 0; i < 2; ++i) {
        CacheBlockRef b = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(b);
        coordinator.Host().CacheHostBlock(b, KeyOf(p_hashes[static_cast<std::size_t>(i)], 0), std::nullopt);
    }
    for (int i = 0; i < 2; ++i) {
        CacheBlockRef b = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(b);
        coordinator.Host().CacheHostBlock(b, KeyOf(q_hashes[static_cast<std::size_t>(i)], 0), std::nullopt);
    }
    hp.reset();
    hq.reset();

    // Acquire 1 block of group 1 (needs 1 empty LCM parent) -> must evict both
    // P1 and P0 cleanly and keep Q0 -> Q1 intact with strict prefix closure.
    CacheBlockRef g1 = coordinator.Host().AcquireHostBlock(1, 0);
    ASSERT_TRUE(g1);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[0], 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(p_hashes[1], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[0], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(q_hashes[1], 0)));
    AssertHostPrefixClosure(coordinator, host_pool);
    g1.reset();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(SlruHostCache, MultiGroupSharedHostPoolRespectsPoolWide75PercentCap) {
    // Two cached groups sharing one Host pool:
    //   Group 0 (Full, packing=4) -> weight 1 per block
    //   Group 1 (SWA,  packing=2) -> weight 2 per block
    // 4 LCM blocks = 16 weight units -> 75% Protected cap = 12 weight units (3.0 LCM parents).
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2 * kPageTokens,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kPageTokens}};
    BlockPool device_pool(16, {4, 2});
    BlockPool host_pool(4, {4, 2});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Insert 8 blocks of group 0 (2 parents) and 4 blocks of group 1 (2 parents),
    // then hit all of them to promote them. Combined Protected weight must never exceed 12!
    std::vector<CacheKey> g0_keys;
    std::vector<CacheKey> g1_keys;
    for (int i = 0; i < 8; ++i) {
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(blk);
        const CacheKey key = KeyOf("g0_" + std::to_string(i), /*group_id=*/0);
        coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        g0_keys.push_back(key);
    }
    for (int i = 0; i < 4; ++i) {
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(1, 0);
        ASSERT_TRUE(blk);
        const CacheKey key = KeyOf("g1_" + std::to_string(i), /*group_id=*/1);
        coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        g1_keys.push_back(key);
    }
    const auto protected_weight = [&] {
        return coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool) * 1 +
               coordinator.GroupPrefixIndex(1).SlruProtectedCount(host_pool) * 2;
    };
    for (const CacheKey& key : g0_keys) {
        coordinator.Host().TouchHostKeys(std::span{&key, 1}, /*promote_slru=*/true);
        EXPECT_LE(protected_weight(), 12);
    }
    EXPECT_EQ(protected_weight(), 8);
    for (const CacheKey& key : g1_keys) {
        coordinator.Host().TouchHostKeys(std::span{&key, 1}, /*promote_slru=*/true);
        EXPECT_LE(protected_weight(), 12);
    }
    // Promoting all 4 group-1 blocks (weight 8) alongside group-0 (weight 8) must
    // have demoted the oldest 4 group-0 blocks to stay exactly at cap 12.
    EXPECT_EQ(protected_weight(), 12);
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), 4);
    EXPECT_EQ(coordinator.GroupPrefixIndex(1).SlruProtectedCount(host_pool), 4);
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(SlruHostCache, FinishedProtectedSessionsAgeOutUnderNewProtectedTraffic) {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(32, {1});
    BlockPool host_pool(8, {1});  // 75% cap = 6 Protected blocks, 2 Probationary blocks.
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());
    TierTransferManager transfers{coordinator};

    // Session 0 (finished early): 2 pages, promoted to Protected.
    const auto old_session = HashPages(TokenRun(2 * kPageTokens, 100));
    PublishAndWriteThroughToHost(coordinator, transfers, old_session);
    PublishAndWriteThroughToHost(coordinator, transfers, old_session);
    ASSERT_EQ(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), 2);

    // Three newer active sessions (2 pages each = 6 pages = full 75% Protected cap)
    // all get hit >= 2 times, pushing old_session out of Protected into Probationary.
    std::vector<std::vector<std::string>> active_sessions;
    for (int s = 1; s <= 3; ++s) {
        auto hashes = HashPages(TokenRun(2 * kPageTokens, 1000 * s));
        PublishAndWriteThroughToHost(coordinator, transfers, hashes);
        PublishAndWriteThroughToHost(coordinator, transfers, hashes);
        active_sessions.push_back(std::move(hashes));
    }
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), 6);
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).Inspect(host_pool, KeyOf(old_session[0]))->metadata.eviction.slru_tier,
              0u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).Inspect(host_pool, KeyOf(old_session[1]))->metadata.eviction.slru_tier,
              0u);

    // Now 1-shot writes flush Probationary: the finished old_session ages out and
    // evicts cleanly, while all 3 newer active sessions stay resident!
    for (int i = 0; i < 4; ++i) {
        PublishAndWriteThroughToHost(coordinator, transfers, HashPages(TokenRun(kPageTokens, 50000 + 100 * i)));
    }
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(old_session[0])));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(old_session[1])));
    for (const auto& hashes : active_sessions) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
    }
    AssertHostPrefixClosure(coordinator, host_pool);
}

TEST(SlruSimulation, MultiTurnAgenticRootsSurviveContinuousOneShotTailScanWriteThrough) {
    // Host L2 = 64 blocks (75% Protected cap = 48 blocks, Probationary = 16 blocks).
    // 8 active multi-turn sessions * 4-page prefix roots = 32 blocks.
    // Scan = 40 distinct 4-page 1-shot requests = 160 blocks (2.5x Host L2 capacity).
    constexpr std::int32_t kHostBlocks = 64;
    constexpr std::int32_t kDeviceBlocks = 16;
    constexpr int kNumSessions = 8;
    constexpr int kRootPages = 4;
    constexpr int kScanRequests = 40;
    constexpr int kScanPages = 4;

    const auto run_policy = [&](const PrefixCacheEvictionConfig& policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(kDeviceBlocks, {1});
        BlockPool host_pool(kHostBlocks, {1});
        CacheCoordinator coordinator =
            MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                            /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                            /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(policy);
        TierTransferManager transfers{coordinator};

        std::vector<std::vector<std::string>> session_roots;
        session_roots.reserve(kNumSessions);
        for (int s = 0; s < kNumSessions; ++s) {
            session_roots.push_back(HashPages(TokenRun(kRootPages * kPageTokens, 10000 * (s + 1))));
        }

        // Turn 1: initial prefill writes each session's 4-page prefix root.
        for (int s = 0; s < kNumSessions; ++s) {
            PublishAndWriteThroughToHost(coordinator, transfers, session_roots[s]);
        }
        // Turn 2: each active session returns and extends its root with a 2-page tail.
        // The root blocks experience their 2nd access (hit on Device or Host).
        for (int s = 0; s < kNumSessions; ++s) {
            std::vector<std::int32_t> turn2 = TokenRun(kRootPages * kPageTokens, 10000 * (s + 1));
            const auto tail = TokenRun(2 * kPageTokens, 500000 + 100 * s);
            turn2.insert(turn2.end(), tail.begin(), tail.end());
            PublishAndWriteThroughToHost(coordinator, transfers, HashPages(turn2));
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            EXPECT_EQ(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), kNumSessions * kRootPages);
        }

        // Continuous 1-shot tail scan (2.5x Host L2 capacity).
        for (int r = 0; r < kScanRequests; ++r) {
            PublishAndWriteThroughToHost(coordinator, transfers,
                                         HashPages(TokenRun(kScanPages * kPageTokens, 900000 + 1000 * r)));
        }

        // Turn 3: measure surviving prefix root pages on Host L2 for all active sessions.
        int surviving_root_pages = 0;
        int surviving_full_sessions = 0;
        for (int s = 0; s < kNumSessions; ++s) {
            const PrefixProbe probe = coordinator.Prober().ProbePrefix(session_roots[s]);
            const int matched_pages = probe.host.num_common_tokens / kPageTokens;
            surviving_root_pages += matched_pages;
            if (matched_pages == kRootPages) {
                ++surviving_full_sessions;
            }
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            EXPECT_LE(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), (kHostBlocks * 3) / 4);
            AssertHostPrefixClosure(coordinator, host_pool);
        }
        return std::pair{surviving_root_pages, surviving_full_sessions};
    };

    const auto [lru_pages, lru_sessions] = run_policy(PrefixCacheEvictionConfig::Lru());
    const auto [slru_pages, slru_sessions] = run_policy(PrefixCacheEvictionConfig::Slru());
    std::cout << "[SLRU Write-Through Simulation] LRU retained " << lru_pages << "/" << (kNumSessions * kRootPages)
              << " root pages (" << lru_sessions << "/" << kNumSessions << " sessions); SLRU retained " << slru_pages
              << "/" << (kNumSessions * kRootPages) << " root pages (" << slru_sessions << "/" << kNumSessions
              << " sessions)\n";

    EXPECT_EQ(lru_pages, 0);
    EXPECT_EQ(lru_sessions, 0);
    EXPECT_EQ(slru_pages, kNumSessions * kRootPages);
    EXPECT_EQ(slru_sessions, kNumSessions);
}

TEST(SlruSimulation, MultiTurnAgenticRootsSurviveContinuousOneShotTailScanWriteBack) {
    // Write-back Host L2 (planHostSegments): Device L1 = 8 blocks, Host L2 = 64 blocks.
    // 8 active sessions * 4-page roots = 32 blocks (evicted from Device to Host, hit
    // on Turn 2 from Host -> promoted to Protected), followed by 40 * 4-page 1-shot
    // requests (160 blocks = 2.5x Host capacity) streaming through Device -> Host write-back.
    constexpr std::int32_t kDeviceBlocks = 8;
    constexpr std::int32_t kHostBlocks = 64;
    constexpr int kNumSessions = 8;
    constexpr int kRootPages = 4;
    constexpr int kScanRequests = 40;
    constexpr int kScanPages = 4;

    const auto run_policy = [&](const PrefixCacheEvictionConfig& policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(kDeviceBlocks, {1});
        BlockPool host_pool(kHostBlocks, {1});
        CacheCoordinator coordinator =
            MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                            /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                            /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(policy);
        TierTransferManager transfers{coordinator};

        const auto run_request = [&](std::span<const std::string> hashes) {
            std::vector<BlockTable> tables(1);
            const std::int32_t total_tokens = static_cast<std::int32_t>(hashes.size()) * kPageTokens;
            const auto probe = coordinator.Prober().ProbePrefix(hashes);
            const std::int32_t hit_tokens = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
            const std::int32_t missing_tokens = total_tokens - hit_tokens;
            auto admission = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                          GroupDemand{.extent = DenseGrowth{missing_tokens}});
            ASSERT_TRUE(admission.has_value());
            WriteBackDrain(transfers);
            if (missing_tokens > 0) {
                CacheCompletedBlocksForTest(coordinator, tables, hashes, admission->access_epoch,
                                            hit_tokens / kPageTokens, total_tokens, CacheBoundaryKind::kEndpoint,
                                            /*stream_completed_to_host=*/false, /*publish_state=*/false);
            }
            coordinator.Free(tables);
            coordinator.CollectDeadEntries();
        };

        std::vector<std::vector<std::string>> session_roots;
        session_roots.reserve(kNumSessions);
        for (int s = 0; s < kNumSessions; ++s) {
            session_roots.push_back(HashPages(TokenRun(kRootPages * kPageTokens, 20000 * (s + 1))));
        }

        // Turn 1: write all 8 session roots through Device (8-block Device writes back earlier
        // sessions to Host as later ones arrive; flush the last 2 to Host via 2 dummy pages).
        for (int s = 0; s < kNumSessions; ++s) {
            run_request(session_roots[s]);
        }
        for (int flush = 0; flush < 2; ++flush) {
            run_request(HashPages(TokenRun(kRootPages * kPageTokens, 300000 + 100 * flush)));
        }

        // Turn 2: each session hits its root on Host L2 (promoting to Protected under SLRU)
        // and extends with a 2-page tail.
        for (int s = 0; s < kNumSessions; ++s) {
            std::vector<std::int32_t> turn2 = TokenRun(kRootPages * kPageTokens, 20000 * (s + 1));
            const auto tail = TokenRun(2 * kPageTokens, 600000 + 100 * s);
            turn2.insert(turn2.end(), tail.begin(), tail.end());
            run_request(HashPages(turn2));
        }

        // Continuous 1-shot tail scan (160 blocks = 2.5x Host capacity).
        for (int r = 0; r < kScanRequests; ++r) {
            run_request(HashPages(TokenRun(kScanPages * kPageTokens, 950000 + 1000 * r)));
        }

        int surviving_root_pages = 0;
        int surviving_full_sessions = 0;
        for (int s = 0; s < kNumSessions; ++s) {
            const PrefixProbe probe = coordinator.Prober().ProbePrefix(session_roots[s]);
            const int matched_pages = probe.host.num_common_tokens / kPageTokens;
            surviving_root_pages += matched_pages;
            if (matched_pages == kRootPages) {
                ++surviving_full_sessions;
            }
        }
        if (policy.policy == PrefixCacheEvictionConfig::Policy::kSlru) {
            EXPECT_LE(coordinator.GroupPrefixIndex(0).SlruProtectedCount(host_pool), (kHostBlocks * 3) / 4);
            AssertHostPrefixClosure(coordinator, host_pool);
        }
        return std::pair{surviving_root_pages, surviving_full_sessions};
    };

    const auto [lru_pages, lru_sessions] = run_policy(PrefixCacheEvictionConfig::Lru());
    const auto [slru_pages, slru_sessions] = run_policy(PrefixCacheEvictionConfig::Slru());
    std::cout << "[SLRU Write-Back Simulation] LRU retained " << lru_pages << "/" << (kNumSessions * kRootPages)
              << " root pages (" << lru_sessions << "/" << kNumSessions << " sessions); SLRU retained " << slru_pages
              << "/" << (kNumSessions * kRootPages) << " root pages (" << slru_sessions << "/" << kNumSessions
              << " sessions)\n";

    EXPECT_EQ(lru_pages, 0);
    EXPECT_EQ(lru_sessions, 0);
    EXPECT_EQ(slru_pages, kNumSessions * kRootPages);
    EXPECT_EQ(slru_sessions, kNumSessions);
}

TEST(SlruSimulation, SharedL2PoolRetainsActiveSessionRootsUnderOneShotScan) {
    constexpr std::int32_t kPoolBlocks = 64;
    constexpr int kNumSessions = 8;
    constexpr int kRootPages = 4;
    constexpr int kScanRequests = 40;
    constexpr int kScanPages = 4;

    const auto run_policy = [&](const PrefixCacheEvictionConfig& policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        SharedL2Pool pool(specs, kPageTokens, {1}, kPoolBlocks, /*headroom_lcm_blocks=*/0,
                          /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0, policy);

        const auto write_keys = [&](SharedL2Pool::ClientId client, std::span<const std::string> hashes) {
            const std::vector<CacheKey> keys = FullKeys(hashes);
            const std::vector<std::int32_t> buckets(keys.size(), 0);
            std::vector<BoundaryLink> links;
            links.reserve(hashes.size());
            for (std::size_t i = 0; i < hashes.size(); ++i) {
                links.push_back(BoundaryLink{
                    .hash = ContentHash{hashes[i]},
                    .parent_hash = i == 0 ? ContentHash{} : ContentHash{hashes[i - 1]},
                    .boundary_tokens = static_cast<std::int32_t>(i + 1) * kPageTokens,
                    .tail_tokens = 0,
                });
            }
            const SharedL2Pool::Reservation res = pool.Reserve(client, keys, buckets);
            if (res.ticket != 0) {
                pool.Commit(client, res.ticket, {}, links);
            }
        };

        std::vector<std::vector<std::int32_t>> session_tokens;
        std::vector<std::vector<std::string>> session_hashes;
        for (int s = 0; s < kNumSessions; ++s) {
            auto tokens = TokenRun(kRootPages * kPageTokens, 30000 * (s + 1));
            session_hashes.push_back(HashPages(tokens));
            session_tokens.push_back(std::move(tokens));
        }

        // Turn 1: write all 8 session roots (enter Probationary).
        for (int s = 0; s < kNumSessions; ++s) {
            write_keys(/*client=*/1, session_hashes[s]);
        }
        // Turn 2: half promoted via SharedL2Pool::Lookup (PinHostPrefix),
        // half promoted via SharedL2Pool::Touch (TouchHostKeys from Device hits).
        for (int s = 0; s < kNumSessions / 2; ++s) {
            const PromptPrefix prefix{
                .prefix_hashes = session_hashes[s],
                .tokens = session_tokens[s],
                .max_tokens = static_cast<std::int32_t>(session_tokens[s].size()),
            };
            const SharedL2Pool::Hit hit = pool.Lookup(/*client=*/2, prefix);
            EXPECT_EQ(hit.num_tokens, kRootPages * kPageTokens);
            if (hit.ticket != 0) {
                pool.Release(/*client=*/2, hit.ticket);
            }
        }
        for (int s = kNumSessions / 2; s < kNumSessions; ++s) {
            pool.Touch(FullKeys(session_hashes[s]));
        }

        // Continuous 1-shot scan (160 blocks = 2.5x pool capacity).
        for (int r = 0; r < kScanRequests; ++r) {
            const auto scan_hashes = HashPages(TokenRun(kScanPages * kPageTokens, 800000 + 1000 * r));
            write_keys(/*client=*/1, scan_hashes);
        }

        // Turn 3: check surviving active session roots via Lookup.
        int surviving_root_pages = 0;
        int surviving_full_sessions = 0;
        for (int s = 0; s < kNumSessions; ++s) {
            const PromptPrefix prefix{
                .prefix_hashes = session_hashes[s],
                .tokens = session_tokens[s],
                .max_tokens = static_cast<std::int32_t>(session_tokens[s].size()),
            };
            const SharedL2Pool::Hit hit = pool.Lookup(/*client=*/3, prefix);
            const int matched_pages = hit.num_tokens / kPageTokens;
            surviving_root_pages += matched_pages;
            if (matched_pages == kRootPages) {
                ++surviving_full_sessions;
            }
            if (hit.ticket != 0) {
                pool.Release(/*client=*/3, hit.ticket);
            }
        }
        EXPECT_TRUE(pool.ClearCache());
        EXPECT_EQ(pool.GetStats().cached_blocks, 0);
        EXPECT_EQ(pool.GetStats().empty_lcm_blocks, kPoolBlocks);
        return std::pair{surviving_root_pages, surviving_full_sessions};
    };

    const auto [lru_pages, lru_sessions] = run_policy(PrefixCacheEvictionConfig::Lru());
    const auto [slru_pages, slru_sessions] = run_policy(PrefixCacheEvictionConfig::Slru());
    std::cout << "[SLRU SharedL2Pool Simulation] LRU retained " << lru_pages << "/" << (kNumSessions * kRootPages)
              << " root pages (" << lru_sessions << "/" << kNumSessions << " sessions); SLRU retained " << slru_pages
              << "/" << (kNumSessions * kRootPages) << " root pages (" << slru_sessions << "/" << kNumSessions
              << " sessions)\n";

    EXPECT_EQ(lru_pages, 0);
    EXPECT_EQ(lru_sessions, 0);
    EXPECT_EQ(slru_pages, kNumSessions * kRootPages);
    EXPECT_EQ(slru_sessions, kNumSessions);
}

TEST(SlruPrefixIndex, ScatteredLongProtectedChainDemotesDeepestFirstInLogN) {
    // Place a 2,000-page chain in scrambled physical slots (non-monotonic
    // block locations) and promote every page at the same epoch. Demoting the
    // chain must peel deepest logical_block_index first in O(N log N) total
    // without walking parent->child chains on each demotion.
    constexpr std::int32_t kChainLen = 2000;
    BlockPool pool(kChainLen, {1});
    PrefixCacheIndex index(kFullGroup);
    index.EnableSlru(pool, /*protected_capacity=*/kChainLen);

    std::vector<CacheBlockRef> raw_blocks;
    raw_blocks.reserve(kChainLen);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        raw_blocks.push_back(pool.AcquireBlock(kFullGroup));
    }
    // Scramble physical slot assignment across logical indices.
    std::vector<std::int32_t> perm(kChainLen);
    std::iota(perm.begin(), perm.end(), 0);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        std::swap(perm[static_cast<std::size_t>(i)], perm[static_cast<std::size_t>((i * 7919 + 104729) % kChainLen)]);
    }
    std::vector<CacheKey> keys;
    keys.reserve(kChainLen);
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        CacheKey key = KeyOf("scattered_" + std::to_string(i));
        CacheBlockRef blk = std::move(raw_blocks[static_cast<std::size_t>(perm[static_cast<std::size_t>(i)])]);
        index.Register(pool, blk, key, /*access_epoch=*/10, /*logical_block_index=*/i, CacheBoundaryKind::kEndpoint,
                       nullptr, nullptr);
        index.TouchExisting(pool, std::span{&key, 1}, std::span{&blk, 1}, /*access_epoch=*/10, nullptr,
                            /*promote_slru=*/true);
        keys.push_back(std::move(key));
    }
    ASSERT_EQ(index.SlruProtectedCount(pool), kChainLen);

    const auto start = std::chrono::steady_clock::now();
    for (std::int32_t i = 0; i < kChainLen; ++i) {
        const std::int32_t expected_idx = kChainLen - 1 - i;
        ASSERT_TRUE(index.DemoteOldestProtected(pool, /*refresh_epoch=*/100 + static_cast<std::uint64_t>(i)));
        EXPECT_EQ(index.Inspect(pool, keys[static_cast<std::size_t>(expected_idx)])->metadata.eviction.slru_tier, 0u);
    }
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    EXPECT_EQ(index.SlruProtectedCount(pool), 0);
    // O(N log N) takes ~1-5 ms even under unoptimized debug/sanitizer builds;
    // quadratic chain walking would take hundreds of ms.
    EXPECT_LT(elapsed_ms, 500) << "Protected demotion took " << elapsed_ms << " ms for " << kChainLen << " pages";
}

TEST(SlruHostCache, RepeatedSingleBlockWriteThroughEvictionsOnLongChainStayLinear) {
    // Write a 500-page Probationary chain with strictly ascending epochs
    // (1..500), then issue 500 consecutive 1-block AcquireHostBlocks calls.
    // Maintaining closed-group Host leaves directly must keep every single
    // placement O(1) candidates (block_candidates == 1) rather than scanning
    // all remaining ancestors on every pass.
    constexpr std::int32_t kChainPages = 500;
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device_pool(kChainPages + 8, {1});
    BlockPool host_pool(kChainPages, {1});
    CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(kChainPages * kPageTokens, 1000);
    const auto hashes = HashPages(tokens);
    const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
    auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
    for (std::int32_t i = 0; i < kChainPages; ++i) {
        CacheBlockRef blk = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(blk);
        coordinator.Host().CacheHostBlock(blk, KeyOf(hashes[static_cast<std::size_t>(i)]), std::nullopt);
    }
    hold.reset();
    ASSERT_EQ(coordinator.Host().NumHostCachedBlocks(), kChainPages);

    std::vector<CacheBlockRef> held;
    held.reserve(kChainPages);
    std::size_t total_candidates = 0;
    const std::vector<std::uint32_t> one_group{0};
    const std::vector<std::int32_t> one_bucket{0};
    for (std::int32_t step = 0; step < kChainPages; ++step) {
        auto batch = coordinator.Host().AcquireHostBlocks(one_group, one_bucket);
        ASSERT_EQ(batch.stats.allocated, 1u);
        EXPECT_LE(batch.stats.block_candidates, 2u)
            << "step " << step << " scanned " << batch.stats.block_candidates << " candidates instead of O(1) leaf";
        total_candidates += batch.stats.block_candidates;
        // Deepest remaining page must have been evicted leaf-to-root.
        const std::size_t evicted_idx = static_cast<std::size_t>(kChainPages - 1 - step);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[evicted_idx])));
        if (evicted_idx > 0) {
            EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[evicted_idx - 1])));
        }
        held.push_back(std::move(batch.blocks.front()));
    }
    EXPECT_EQ(total_candidates, static_cast<std::size_t>(kChainPages));
    held.clear();
    EXPECT_TRUE(coordinator.ClearCache());
}

TEST(SlruHostCache, DiskCleanHostCopyCursorRanksBySlruTierAndPreservesPrefixClosure) {
    // 1) All-Disk-clean Host pool: Probationary blocks must be reclaimed before
    //    Protected blocks on the block placement path (HostCopyCursor).
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(8, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto put_clean = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens) {
            const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            for (const std::string& h : hashes) {
                const CacheKey key = KeyOf(h);
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
                ASSERT_TRUE(hb);
                coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
                const auto meta = coordinator.GroupPrefixIndex(0).MetadataFor(host_pool, hb->Location());
                CacheBlockRef db = disk_pool.AcquireBlock(0);
                ASSERT_TRUE(db);
                coordinator.Disk().CacheDiskBlock(db, key, *meta);
            }
            hold.reset();
        };

        // 4 Protected blocks (older epochs) + 4 Probationary blocks (newer epochs),
        // all Disk-clean and absent from Device.
        std::vector<std::string> prot_hashes;
        std::vector<std::string> prob_hashes;
        for (int i = 0; i < 4; ++i) {
            const auto t = TokenRun(kPageTokens, 1000 + 100 * i);
            const auto h = HashPages(t);
            put_clean(h, t);
            const CacheKey key = KeyOf(h[0]);
            coordinator.Host().TouchHostKeys(std::span{&key, 1}, /*promote_slru=*/true);
            prot_hashes.push_back(h[0]);
        }
        for (int i = 0; i < 4; ++i) {
            const auto t = TokenRun(kPageTokens, 5000 + 100 * i);
            const auto h = HashPages(t);
            put_clean(h, t);
            prob_hashes.push_back(h[0]);
        }

        const std::vector<std::uint32_t> four_groups(4, 0);
        const std::vector<std::int32_t> four_buckets(4, 0);
        auto batch = coordinator.Host().AcquireHostBlocks(four_groups, four_buckets);
        ASSERT_EQ(batch.stats.allocated, 4u);
        // All 4 Probationary blocks must leave; all 4 Protected blocks must stay!
        for (const std::string& h : prob_hashes) {
            EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        for (const std::string& h : prot_hashes) {
            EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(h)));
        }
        batch.blocks.clear();
        EXPECT_TRUE(coordinator.ClearCache());
    }

    // 2) Disk-clean prefix closure: older Protected Disk-clean parent P0 with
    //    newer Probationary Disk-clean child P1 (neither on Device). A 1-block
    //    placement must evict P1 (child) and NEVER P0 (parent) alone!
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(2, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto tokens = TokenRun(2 * kPageTokens, 9000);
        const auto hashes = HashPages(tokens);
        const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
        auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
        for (const std::string& h : hashes) {
            const CacheKey key = KeyOf(h);
            CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
            ASSERT_TRUE(hb);
            coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
            const auto meta = coordinator.GroupPrefixIndex(0).MetadataFor(host_pool, hb->Location());
            CacheBlockRef db = disk_pool.AcquireBlock(0);
            ASSERT_TRUE(db);
            coordinator.Disk().CacheDiskBlock(db, key, *meta);
        }
        hold.reset();
        const CacheKey p0_key = KeyOf(hashes[0]);
        coordinator.Host().TouchHostKeys(std::span{&p0_key, 1}, /*promote_slru=*/true);

        CacheBlockRef acquired = coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(acquired);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
        AssertHostPrefixClosure(coordinator, host_pool);
        acquired.reset();
        EXPECT_TRUE(coordinator.ClearCache());
    }

    // 3) Multi-State Disk-clean ranking by max(SLRU tier, epoch) across siblings.
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device_pool(16, {1, 1});
        BlockPool host_pool(4, {1, 1});
        BlockPool disk_pool(16, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto put_state_pair = [&](const std::string& h) {
            for (std::uint32_t g : {0u, 1u}) {
                const CacheKey key = KeyOf(h, g);
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(g, 0);
                ASSERT_TRUE(hb);
                coordinator.Host().CacheHostBlock(hb, key, std::nullopt);
                const auto meta =
                    coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g)).MetadataFor(host_pool, hb->Location());
                CacheBlockRef db = disk_pool.AcquireBlock(g);
                ASSERT_TRUE(db);
                coordinator.Disk().CacheDiskBlock(db, key, *meta);
            }
        };
        // Pair A: older, one State sibling promoted to Protected -> max tier = 1.
        // Pair B: newer, both State siblings Probationary -> max tier = 0.
        put_state_pair("state_pair_a");
        const CacheKey a_sib1 = KeyOf("state_pair_a", 1);
        coordinator.Host().TouchHostKeys(std::span{&a_sib1, 1}, /*promote_slru=*/true);
        put_state_pair("state_pair_b");

        const auto victims = DiskCleanHostCopies(CacheCoordinatorTestAccess::Store(coordinator));
        ASSERT_EQ(victims.size(), 2u);
        // Pair B (tier 0) must come before Pair A (max sibling tier 1).
        EXPECT_EQ(victims[0].slru_tier, 0u);
        EXPECT_EQ(victims[1].slru_tier, 1u);
        EXPECT_TRUE(coordinator.ClearCache());
    }
}

TEST(SlruHostCache, DiskCleanerPrioritizesProbationaryOverProtectedAndDeepestFirst) {
    // KV-only Disk cleaner: an older Protected chain and a newer Probationary
    // chain are both dirty on Host; cleaning budget covers 1 chain -> must
    // clean the Probationary chain (which SLRU evicts first), not the Protected one.
    {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        BlockPool device_pool(16, {1});
        BlockPool host_pool(8, {1});
        BlockPool disk_pool(16, {1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        DiskConfig cfg{};
        cfg.max_operations = 4;
        cfg.max_host_blocks = 8;
        cfg.max_write_host_blocks = 4;  // target = 4 parents; fill Host so empty < 4
        cfg.max_blocks_per_operation = 2;
        cfg.max_queued_cleanings = 8;
        cfg.min_prefetch_tokens = 1;
        cfg.wait_timeout_us = 1000;
        cfg.ready_timeout_us = 1000;
        DiskTransferManager disks{coordinator, cfg};

        const auto place_chain = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens,
                                     std::uint64_t epoch) {
            const CompletedPages pub{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            for (std::size_t i = 0; i < hashes.size(); ++i) {
                CacheBlockRef hb = coordinator.Host().AcquireHostBlock(0, 0);
                ASSERT_TRUE(hb);
                PrefixCacheIndex::CachedBlockMetadata meta{};
                meta.eviction.last_access_epoch = epoch;
                meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
                meta.max_access_epoch = epoch;
                coordinator.Host().CacheHostBlock(hb, KeyOf(hashes[i]), meta);
            }
            hold.reset();
        };

        // Chain A (2 pages, older epoch 10, promoted to Protected).
        const auto t_prot = TokenRun(2 * kPageTokens, 100);
        const auto h_prot = HashPages(t_prot);
        place_chain(h_prot, t_prot, 10);
        coordinator.Host().TouchHostKeys(FullKeys(h_prot), /*promote_slru=*/true);

        // Chain B (2 pages, newer epoch 50, Probationary).
        const auto t_prob = TokenRun(2 * kPageTokens, 200);
        const auto h_prob = HashPages(t_prob);
        place_chain(h_prob, t_prob, 50);

        // Filler (2 pages, epoch 100, Probationary) so empty parents = 2 < target 4.
        const auto t_fill = TokenRun(2 * kPageTokens, 300);
        const auto h_fill = HashPages(t_fill);
        place_chain(h_fill, t_fill, 100);

        disks.StartCleaning();
        const auto writes = disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});

        // Probationary Chain B must be cleaned to Disk; Protected Chain A stays dirty!
        for (const std::string& h : h_prob) {
            EXPECT_TRUE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h)));
        }
        for (const std::string& h : h_prot) {
            EXPECT_FALSE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h)));
        }
        EXPECT_TRUE(coordinator.ClearCache());
    }

    // Hybrid Disk cleaner: older Protected checkpoint vs newer Probationary
    // checkpoint -> Disk cleaner must write the Probationary checkpoint first!
    {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        BlockPool device_pool(16, {1, 1});
        BlockPool host_pool(8, {1, 1});
        BlockPool disk_pool(16, {1, 1});
        CacheCoordinator coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                                       &host_pool, &disk_pool, /*snapshot_pool=*/nullptr,
                                                       /*stream_device_cache_to_host=*/false,
                                                       /*write_back_evictions=*/true,
                                                       /*checkpoint_retention_requests=*/0);
        coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        DiskConfig cfg{};
        cfg.max_operations = 4;
        cfg.max_host_blocks = 8;
        cfg.max_write_host_blocks = 4;
        cfg.max_blocks_per_operation = 2;
        cfg.max_queued_cleanings = 8;
        cfg.min_prefetch_tokens = 1;
        cfg.wait_timeout_us = 1000;
        cfg.ready_timeout_us = 1000;
        DiskTransferManager disks{coordinator, cfg};

        const auto place_ckpt = [&](std::span<const std::string> hashes, std::span<const std::int32_t> tokens,
                                    std::uint64_t epoch) {
            const CompletedPages pub{
                .tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = 0, .publish_state = true};
            auto hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(pub);
            PrefixCacheIndex::CachedBlockMetadata meta{};
            meta.eviction.last_access_epoch = epoch;
            meta.eviction.logical_block_index = 0;
            meta.max_access_epoch = epoch;
            CacheBlockRef kv = coordinator.Host().AcquireHostBlock(0, 0);
            CacheBlockRef st = coordinator.Host().AcquireHostBlock(1, 0);
            ASSERT_TRUE(kv && st);
            coordinator.Host().CacheHostBlock(kv, KeyOf(hashes[0], 0), meta);
            coordinator.Host().CacheHostBlock(st, KeyOf(hashes[0], 1), meta);
            hold.reset();
        };

        const auto t_a = TokenRun(kPageTokens, 100);
        const auto h_a = HashPages(t_a);
        place_ckpt(h_a, t_a, 10);
        const std::array<CacheKey, 2> a_keys{KeyOf(h_a[0], 0), KeyOf(h_a[0], 1)};
        coordinator.Host().TouchHostKeys(a_keys, /*promote_slru=*/true);

        const auto t_b = TokenRun(kPageTokens, 200);
        const auto h_b = HashPages(t_b);
        place_ckpt(h_b, t_b, 50);

        const auto t_c = TokenRun(kPageTokens, 300);
        const auto h_c = HashPages(t_c);
        place_ckpt(h_c, t_c, 100);

        disks.StartCleaning();
        const auto writes = disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});

        EXPECT_TRUE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h_b[0], 1)));
        EXPECT_FALSE(coordinator.Disk().ContainsDiskCachedBlock(KeyOf(h_a[0], 1)));
        EXPECT_TRUE(coordinator.ClearCache());
    }
}

TEST(SlruSharedL2Pool, ReserveRefreshesWithoutPromotingWhileTouchAndLookupPromote) {
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    SharedL2Pool pool(specs, kPageTokens, {1}, /*num_lcm_blocks=*/4, /*headroom_lcm_blocks=*/0,
                      /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                      PrefixCacheEvictionConfig::Slru());

    const auto t_dup = TokenRun(kPageTokens, 100);
    const auto h_dup = HashPages(t_dup);
    const auto t_hit = TokenRun(kPageTokens, 200);
    const auto h_hit = HashPages(t_hit);
    const auto link_for = [](const std::string& h) {
        return std::vector<BoundaryLink>{
            BoundaryLink{.hash = ContentHash{h}, .parent_hash = ContentHash{}, .boundary_tokens = kPageTokens}};
    };

    // Rank 1 writes cold prefix `h_dup` and `h_hit`.
    {
        const auto r1 = pool.Reserve(/*client=*/1, FullKeys(h_dup), std::vector<std::int32_t>{0});
        ASSERT_NE(r1.ticket, 0u);
        pool.Commit(/*client=*/1, r1.ticket, {}, link_for(h_dup[0]));
        const auto r2 = pool.Reserve(/*client=*/1, FullKeys(h_hit), std::vector<std::int32_t>{0});
        ASSERT_NE(r2.ticket, 0u);
        pool.Commit(/*client=*/1, r2.ticket, {}, link_for(h_hit[0]));
    }

    // Rank 2 offers a duplicate cold write of `h_dup` via Reserve -> returns
    // kHostCached (ticket 0) and refreshes epoch WITHOUT promoting to Protected!
    const auto dup_res = pool.Reserve(/*client=*/2, FullKeys(h_dup), std::vector<std::int32_t>{0});
    EXPECT_EQ(dup_res.ticket, 0u);
    EXPECT_EQ(dup_res.pages[0], SharedL2Pool::kHostCached);

    // Rank 2 genuinely hits `h_hit` via Touch -> promotes `h_hit` to Protected.
    pool.Touch(FullKeys(h_hit));

    // Fill the remaining 2 slots + 4 more 1-shot writes: `h_dup` (Probationary)
    // must be evicted while `h_hit` (Protected) survives!
    for (int i = 0; i < 6; ++i) {
        const auto t = TokenRun(kPageTokens, 1000 + 100 * i);
        const auto h = HashPages(t);
        const auto r = pool.Reserve(/*client=*/3, FullKeys(h), std::vector<std::int32_t>{0});
        ASSERT_NE(r.ticket, 0u);
        pool.Commit(/*client=*/3, r.ticket, {}, link_for(h[0]));
    }

    const SharedL2Pool::Hit dup_lookup = pool.Lookup(
        /*client=*/4, PromptPrefix{.prefix_hashes = h_dup, .tokens = t_dup, .max_tokens = kPageTokens});
    EXPECT_EQ(dup_lookup.num_tokens, 0);
    const SharedL2Pool::Hit hit_lookup = pool.Lookup(
        /*client=*/4, PromptPrefix{.prefix_hashes = h_hit, .tokens = t_hit, .max_tokens = kPageTokens});
    EXPECT_EQ(hit_lookup.num_tokens, kPageTokens);
    pool.Release(/*client=*/4, hit_lookup.ticket);
    EXPECT_TRUE(pool.ClearCache());
}

TEST(SlruSharedL2Pool, PureKvWriteLinksPrefixTreeAndPreservesRootOnSingleSlotEviction) {
    // End-to-end pure-KV rank -> TierTransferManager::StartSharedL2Writes ->
    // SharedL2Pool::Reserve + Commit (with op.prefix_links, zero checkpoints).
    // A 2-page pool filled with [P0, P1] that needs 1 slot must evict leaf P1
    // and retain root P0 so a prefix lookup still matches P0!
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool rank_device(16, {1});
    BlockPool rank_proxy_host(16, {1});
    CacheCoordinator rank_coord = MakeCoordinator(specs, kPageTokens, rank_device, /*enable_l3_storage=*/false,
                                                  &rank_proxy_host, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                  /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                  /*checkpoint_retention_requests=*/0);
    TierTransferManager rank_transfers{rank_coord};
    SharedL2Pool owner_pool(specs, kPageTokens, {1}, /*num_lcm_blocks=*/2, /*headroom_lcm_blocks=*/0,
                            /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                            PrefixCacheEvictionConfig::Slru());

    // Publish 2-page chain [P0, P1] on the rank and start a shared L2 write.
    const auto p_tokens = TokenRun(2 * kPageTokens, 100);
    const auto p_hashes = HashPages(p_tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(rank_coord, tables, 2 * kPageTokens);
    ASSERT_TRUE(adm.has_value());
    CacheCompletedBlocksForTest(rank_coord, tables, p_hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/true,
                                /*publish_state=*/false);
    rank_coord.Free(tables);

    const SharedL2Config limits{.max_writes_in_flight = 4, .max_keys_per_write = 16};
    const std::vector<SharedL2WriteOperation> writes = rank_transfers.StartSharedL2Writes(limits);
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_TRUE(writes[0].checkpoints.empty());
    ASSERT_EQ(writes[0].prefix_links.size(), 2u);
    EXPECT_TRUE(writes[0].prefix_links[0].parent_hash.empty());
    EXPECT_EQ(writes[0].prefix_links[1].parent_hash, ContentHash{p_hashes[0]});

    const auto res = owner_pool.Reserve(/*client=*/1, writes[0].keys, writes[0].buckets);
    ASSERT_NE(res.ticket, 0u);
    owner_pool.Commit(/*client=*/1, res.ticket, writes[0].checkpoints, writes[0].prefix_links);
    rank_transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{.op_id = writes[0].op_id});

    // Pool is now full (2/2) with P0 -> P1 (ascending epochs in Probationary).
    // Reserve 1 slot for an unrelated page Q0: must evict leaf P1, keeping P0!
    const auto q_tokens = TokenRun(kPageTokens, 500);
    const auto q_hashes = HashPages(q_tokens);
    const auto q_res = owner_pool.Reserve(/*client=*/2, FullKeys(q_hashes), std::vector<std::int32_t>{0});
    ASSERT_NE(q_res.ticket, 0u);
    owner_pool.Commit(
        /*client=*/2, q_res.ticket, {},
        std::vector<BoundaryLink>{BoundaryLink{
            .hash = ContentHash{q_hashes[0]}, .parent_hash = ContentHash{}, .boundary_tokens = kPageTokens}});

    // Lookup of [P0, P1] must still hit the shorter prefix P0 (4 tokens)!
    const SharedL2Pool::Hit hit = owner_pool.Lookup(
        /*client=*/3, PromptPrefix{.prefix_hashes = p_hashes, .tokens = p_tokens, .max_tokens = 2 * kPageTokens});
    EXPECT_EQ(hit.num_tokens, kPageTokens);
    ASSERT_NE(hit.ticket, 0u);
    owner_pool.Release(/*client=*/3, hit.ticket);

    // Invalid wire prefix link must be rejected before mutating pool state.
    const auto bad_tokens = TokenRun(kPageTokens, 900);
    const auto bad_hashes = HashPages(bad_tokens);
    const auto bad_res = owner_pool.Reserve(/*client=*/2, FullKeys(bad_hashes), std::vector<std::int32_t>{0});
    ASSERT_NE(bad_res.ticket, 0u);
    EXPECT_THROW(owner_pool.Commit(
                     /*client=*/2, bad_res.ticket, {},
                     std::vector<BoundaryLink>{BoundaryLink{.hash = ContentHash{bad_hashes[0]},
                                                            .parent_hash = ContentHash{bad_hashes[0]},
                                                            .boundary_tokens = kPageTokens}}),
                 std::invalid_argument);
    owner_pool.Disconnect(/*client=*/2);
    EXPECT_TRUE(owner_pool.ClearCache());
}

TEST(SlruHostCache, WriteBackPureKvLazySegmentPlannerPreservesOrderAndScalesWithManyLeaves) {
    // Realistic write-back pure-KV SLRU workload with many distinct branches /
    // Host leaves and Protected saturated at the 75% cap: AcquireHostSegments
    // must stream lazily from SlruState::host_leaf_order (without scanning all
    // Host leaves), evict Probationary leaves deepest-first before Protected
    // leaves, preserve prefix closure, and keep promoted roots intact.
    constexpr std::int32_t kNumHotSessions = 400;
    constexpr std::int32_t kHotChainLen = 4;  // 1,600 blocks -> Protected (cap 75% of 2400 = 1800)
    constexpr std::int32_t kNumColdLeaves = 400;
    constexpr std::int32_t kColdChainLen = 2;  // 800 blocks -> Probationary (fills remaining 25%)
    constexpr std::int32_t kHostCap = kNumHotSessions * kHotChainLen + kNumColdLeaves * kColdChainLen;

    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{16, {1}};
    BlockPool host{kHostCap, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    std::vector<std::vector<std::string>> hot_hashes;
    hot_hashes.reserve(kNumHotSessions);
    for (std::int32_t s = 0; s < kNumHotSessions; ++s) {
        const auto tokens = TokenRun(kHotChainLen * kPageTokens, 100000 + s * 100);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kHotChainLen * kPageTokens);
        ASSERT_TRUE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kHotChainLen * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < kHotChainLen; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            ASSERT_TRUE(hblk);
            coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                        PrefixCacheIndex::CachedBlockMetadata{
                                            .eviction = {.last_access_epoch = adm->access_epoch,
                                                         .logical_block_index = p,
                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                        });
        }
        coord.Free(tables);
        // Clear Device so Host copies become Host-only, then promote all 4 pages to Protected.
        coord.ClearDeviceCache();
        const auto keys = FullKeys(hashes);
        coord.Host().TouchHostKeys(keys, /*promote_slru=*/true);
        hot_hashes.push_back(hashes);
    }
    EXPECT_EQ(coord.GroupPrefixIndex(0).SlruProtectedCount(host), kNumHotSessions * kHotChainLen);

    // Fill the remaining 25% Probationary space with 400 cold 2-page chains
    // where root page 0 has an OLDER epoch than leaf page 1 (matching multi-chunk
    // publication order): segment eviction must evict cold leaf page 1 before
    // cold root page 0, and must never evict Protected hot sessions while cold
    // Probationary leaves remain.
    std::vector<std::vector<std::string>> cold_hashes;
    cold_hashes.reserve(kNumColdLeaves);
    for (std::int32_t c = 0; c < kNumColdLeaves; ++c) {
        const auto tokens = TokenRun(kColdChainLen * kPageTokens, 500000 + c * 100);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kColdChainLen * kPageTokens);
        ASSERT_TRUE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kColdChainLen * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < kColdChainLen; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            ASSERT_TRUE(hblk);
            coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = adm->access_epoch + static_cast<std::uint64_t>(p),
                                 .logical_block_index = p,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                });
        }
        coord.Free(tables);
        coord.ClearDeviceCache();
        cold_hashes.push_back(hashes);
    }
    EXPECT_EQ(coord.Host().NumHostCachedBlocks(), kHostCap);

    // Place 400 single-block segments via AcquireHostSegments: should evict
    // cold leaf page 1 (strictly before cold root page 0 for every cold chain)
    // while retaining 100% of hot Protected sessions.
    for (std::int32_t i = 0; i < kNumColdLeaves; ++i) {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        ASSERT_EQ(batch.stats.allocated, 1u);
        const auto scan_tokens = TokenRun(kPageTokens, 900000 + i * 10);
        const auto scan_hashes = HashPages(scan_tokens);
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, kPageTokens);
        ASSERT_TRUE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, scan_hashes, adm->access_epoch, 0, kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coord.Host().CacheHostBlock(batch.blocks[0], KeyOf(scan_hashes[0]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 0,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
        coord.Free(tables);
        coord.ClearDeviceCache();
    }

    // Every cold chain must preserve prefix closure (never leaf without root),
    // and every hot Protected session must remain 100% intact.
    for (const auto& ch : cold_hashes) {
        const bool has_root = coord.Host().ContainsHostCachedBlock(KeyOf(ch[0]));
        const bool has_leaf = coord.Host().ContainsHostCachedBlock(KeyOf(ch[1]));
        EXPECT_FALSE(has_leaf && !has_root);
    }
    std::int32_t retained_hot = 0;
    for (const auto& hh : hot_hashes) {
        for (const std::string& h : hh) {
            if (coord.Host().ContainsHostCachedBlock(KeyOf(h))) {
                ++retained_hot;
            }
        }
    }
    EXPECT_EQ(retained_hot, kNumHotSessions * kHotChainLen);
}

TEST(SlruHostCache, WriteBackPureKvLazySegmentPlannerPrioritizesDeviceDuplicatesAndSkipsPinnedLeaves) {
    // Verify Stage 1 (Device-covered Host leaves), Stage 2 (duplicate_kv),
    // Stage 4 (Probationary before Protected with pinned leaf skipped), and
    // prefix closure in planPureKvSlruHostSegments.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{8, {1}};
    BlockPool host{6, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Chain A [A0, A1]: Host-only, pinned at A1 (so neither A1 nor A0 may be evicted).
    const auto a_hashes = HashPages(TokenRun(2 * kPageTokens, 100));
    // Chain B [B0, B1]: Host-only, Probationary unpinned.
    const auto b_hashes = HashPages(TokenRun(2 * kPageTokens, 200));
    // Chain C [C0, C1]: Resident on BOTH Device and Host, Protected on Host ->
    // Device duplicate must STILL be reclaimed before dirty Host-only Probationary B!
    const auto c_hashes = HashPages(TokenRun(2 * kPageTokens, 300));

    auto publish_chain = [&](const std::vector<std::string>& hashes, bool clear_device) {
        std::vector<BlockTable> tables(1);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        ASSERT_TRUE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < 2; ++p) {
            CacheBlockRef hblk = host.AcquireBlock(0);
            ASSERT_TRUE(hblk);
            coord.Host().CacheHostBlock(
                hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                PrefixCacheIndex::CachedBlockMetadata{
                    .eviction = {.last_access_epoch = adm->access_epoch + static_cast<std::uint64_t>(p),
                                 .logical_block_index = p,
                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                });
        }
        coord.Free(tables);
        if (clear_device) {
            coord.ClearDeviceCache();
        }
    };

    publish_chain(a_hashes, /*clear_device=*/true);
    publish_chain(b_hashes, /*clear_device=*/true);
    publish_chain(c_hashes, /*clear_device=*/false);
    // Promote C to Protected on Host while keeping C resident on Device.
    coord.Host().TouchHostKeys(FullKeys(c_hashes), /*promote_slru=*/true);
    EXPECT_EQ(coord.GroupPrefixIndex(0).SlruProtectedCount(host), 2);
    // Pin A1 on Host so Chain A is blocked.
    CacheBlockRef pin_a1 = coord.GroupPrefixIndex(0).Find(host, KeyOf(a_hashes[1]));
    ASSERT_TRUE(pin_a1);

    // Request 1 block via AcquireHostSegments: must reclaim Device duplicate C1 first!
    {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        ASSERT_EQ(batch.stats.allocated, 1u);
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[1])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[0])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[1])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[1])));
        // Re-park the freed block back into C1? No, drop batch so 1 slot is free,
        // then request 3 blocks so C0 (Device duplicate) + B1 (dirty Probationary leaf)
        // are evicted while pinned Chain A stays intact!
    }
    {
        const std::array<std::uint32_t, 3> groups{0, 0, 0};
        const std::array<std::int32_t, 3> buckets{0, 0, 0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        ASSERT_EQ(batch.stats.allocated, 3u);
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(c_hashes[0])));
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[1])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(b_hashes[0])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[0])));
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(a_hashes[1])));
    }
}

TEST(SlruHostCache, WriteBackPureKvMultiBlockLeafSplitByProtectedCapDemotion) {
    // Regression test: when a multi-block leaf's members are split across SLRU
    // tiers by Protected cap demotion (e.g., group 0 demoted to (tier=0, epoch=20)
    // while group 1 stays at (tier=1, epoch=12)), both dirty and Disk-clean
    // segment planners must compute the lexicographic max EvictionRank ((1, 12)),
    // never (1, 20), so the leaf is evictable and a skipped Disk-clean member
    // never exposes its parent while the leaf remains.
    for (const bool with_disk : {false, true}) {
        const std::vector<CacheGroupSpec> specs{
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
            CacheGroupSpec{
                .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        };
        BlockPool device{8, {1, 1}};
        BlockPool host{4, {1, 1}};  // 4 parents across 2 groups -> pool-wide 75% Protected cap = 3 blocks
        std::unique_ptr<BlockPool> disk;
        if (with_disk) {
            disk = std::make_unique<BlockPool>(8, std::vector<std::int32_t>{1, 1});
        }
        auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, disk.get(),
                                     /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                     /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        const auto tokens = TokenRun(2 * kPageTokens, with_disk ? 2000 : 1000);
        const auto hashes = HashPages(tokens);
        std::vector<BlockTable> tables(2);
        auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
        ASSERT_TRUE(adm.has_value());
        CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        for (std::int32_t p = 0; p < 2; ++p) {
            for (std::uint32_t g = 0; g < 2; ++g) {
                CacheBlockRef hblk = host.AcquireBlock(g);
                ASSERT_TRUE(hblk);
                coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)], g),
                                            PrefixCacheIndex::CachedBlockMetadata{
                                                .eviction = {.last_access_epoch = adm->access_epoch,
                                                             .logical_block_index = p,
                                                             .boundary_kind = CacheBoundaryKind::kEndpoint},
                                            });
                if (with_disk) {
                    CacheBlockRef dblk = disk->AcquireBlock(g);
                    ASSERT_TRUE(dblk);
                    coord.Disk().CacheDiskBlock(dblk, KeyOf(hashes[static_cast<std::size_t>(p)], g),
                                                PrefixCacheIndex::CachedBlockMetadata{
                                                    .eviction = {.last_access_epoch = adm->access_epoch,
                                                                 .logical_block_index = p,
                                                                 .boundary_kind = CacheBoundaryKind::kEndpoint},
                                                });
                }
            }
        }
        coord.Free(tables);
        ASSERT_TRUE(coord.ClearDeviceCache());

        // Promote (g0, P1), then (g1, P1), then (g0, P0) -> fills Protected cap (3/3).
        const CacheKey k_p1_g0 = KeyOf(hashes[1], 0);
        const CacheKey k_p1_g1 = KeyOf(hashes[1], 1);
        const CacheKey k_p0_g0 = KeyOf(hashes[0], 0);
        const CacheKey k_p0_g1 = KeyOf(hashes[0], 1);
        coord.Host().TouchHostKeys(std::span{&k_p1_g0, 1}, /*promote_slru=*/true);
        coord.Host().TouchHostKeys(std::span{&k_p1_g1, 1}, /*promote_slru=*/true);
        coord.Host().TouchHostKeys(std::span{&k_p0_g0, 1}, /*promote_slru=*/true);
        // Promoting (g1, P0) exceeds cap 3 and demotes oldest Protected = (g0, P1)
        // to Probationary at a NEWER epoch while (g1, P1) stays Protected at its older epoch!
        coord.Host().TouchHostKeys(std::span{&k_p0_g1, 1}, /*promote_slru=*/true);

        const auto snap_p1_g0 = coord.GroupPrefixIndex(0).Inspect(host, k_p1_g0);
        const auto snap_p1_g1 = coord.GroupPrefixIndex(1).Inspect(host, k_p1_g1);
        ASSERT_TRUE(snap_p1_g0.has_value() && snap_p1_g1.has_value());
        EXPECT_EQ(snap_p1_g0->metadata.eviction.slru_tier, 0);
        EXPECT_EQ(snap_p1_g1->metadata.eviction.slru_tier, 1);
        EXPECT_GT(snap_p1_g0->metadata.eviction.last_access_epoch, snap_p1_g1->metadata.eviction.last_access_epoch);

        // Request 1 block via AcquireHostSegments: must evict leaf P1 whole
        // (never strand/drop the write, and never expose/evict P0 before P1!).
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        ASSERT_EQ(batch.stats.allocated, 1u) << "with_disk=" << with_disk;
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_g0)) << "with_disk=" << with_disk;
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(k_p1_g1)) << "with_disk=" << with_disk;
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(k_p0_g0)) << "with_disk=" << with_disk;
        EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(k_p0_g1)) << "with_disk=" << with_disk;
        EXPECT_TRUE(coord.ClearCache());
    }
}

TEST(SlruHostCache, MinimizeDoesNotRestoreChildWhenDeviceHasPageZeroGap) {
    // Regression test: when Device lacks page 0 but holds page 1, evicting
    // [page 2 (bucket 0), page 1 (bucket 1)] for a bucket-1 demand must NOT
    // allow Minimize to restore page 2 under evicted page 1.
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = kPageTokens,
        .shard_count = 2,
    }};
    BlockPool device{4, {2}};
    BlockPool host{2, {2}};  // 2 slots in bucket 0, 2 slots in bucket 1
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(3 * kPageTokens, 3000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, 3 * kPageTokens);
    ASSERT_TRUE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 3 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    // Hold 1 bucket-1 slot pinned so [P0 -> b0, P1 -> b1, P2 -> b0] fills Host.
    auto pinned_b1 = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
    ASSERT_EQ(pinned_b1.size(), 1u);
    const std::array<std::int32_t, 3> page_buckets{0, 1, 0};
    for (std::int32_t p = 0; p < 3; ++p) {
        const std::array<std::int32_t, 1> one_bucket{page_buckets[static_cast<std::size_t>(p)]};
        auto hblks = host.AcquireBlocksInBuckets(0, one_bucket);
        ASSERT_EQ(hblks.size(), 1u);
        coord.Host().CacheHostBlock(hblks[0], KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = 10 + static_cast<std::uint64_t>(p),
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Create a page-0 gap on Device while keeping P1 resident on Device.
    ASSERT_TRUE(coord.GroupPrefixIndex(0).Invalidate(device, KeyOf(hashes[0])));
    ASSERT_TRUE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[1])));
    ASSERT_FALSE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[0])));

    // Demand 1 block in bucket 1 via AcquireHostBlocks (TierEvictionPlanner):
    // evicts leaf P2 (bucket 0), then P1 (bucket 1). Minimize must keep BOTH
    // P1 and P2 evicted instead of restoring P2 under evicted P1.
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{1};
    auto batch = coord.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0])));
    EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1])));
    EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[2])));

    batch.blocks.clear();
    pinned_b1.clear();
    EXPECT_TRUE(coord.ClearCache());
}

TEST(SlruHostCache, WriteBackPureKvRepeatedSinglePageEvictionsOnDeviceMirroredChainStayFast) {
    // Regression test: a long chain mirrored on BOTH Device and Host has only
    // 1 Host leaf but N common entries. Repeated single-page AcquireHostSegments
    // calls must choose the smaller Host-leaf traversal (O(1) per call) instead
    // of scanning all N common entries on every eviction.
    constexpr std::int32_t kChainLen = 256;
    const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    BlockPool device{kChainLen + 4, {1}};
    BlockPool host{kChainLen, {1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(kChainLen * kPageTokens, 40000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, kChainLen * kPageTokens);
    ASSERT_TRUE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, kChainLen * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    for (std::int32_t p = 0; p < kChainLen; ++p) {
        CacheBlockRef hblk = host.AcquireBlock(0);
        ASSERT_TRUE(hblk);
        coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Keep all kChainLen pages resident on Device while reclaiming Host one page at a time.
    std::vector<CacheBlockRef> held_replacements;
    held_replacements.reserve(kChainLen);
    for (std::int32_t step = 0; step < kChainLen; ++step) {
        const std::array<std::uint32_t, 1> groups{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array<HostCache::HostSegmentRows, 1> segs{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = coord.Host().AcquireHostSegments(groups, buckets, segs);
        ASSERT_EQ(batch.stats.allocated, 1u);
        const std::size_t expected_evicted = static_cast<std::size_t>(kChainLen - 1 - step);
        EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[expected_evicted])));
        if (expected_evicted > 0) {
            EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[expected_evicted - 1])));
        }
        held_replacements.push_back(std::move(batch.blocks[0]));
    }
    held_replacements.clear();
    EXPECT_TRUE(coord.ClearCache());
}

TEST(SlruHostCache, FailedRetractionBoundaryRollsBackVictimsAndLeavesHostCheckpointUsable) {
    // Regression test: under write-back SLRU, two reclaimable Host slots hold
    // a duplicate KV page P0 and the State checkpoint for P1, while both KV
    // pages [P0, P1] stay on Device. For boundary 0 (unrelated KV) followed by
    // boundary 1 (KV + State, which cannot fit), planHostBoundaries seeds P0
    // for boundary 0 and incremental Fit tries P1's State checkpoint before
    // failing. Rolling back failed-Fit victims and scoping Minimize's parent
    // guard to prefix-closed KV pages must leave P1's Host State checkpoint
    // intact and usable by ProbeHostSuffix over the complete Device KV prefix.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{8, {1, 1}};
    BlockPool host{2, {1, 1}};
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(2 * kPageTokens, 50000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(2);
    auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
    ASSERT_TRUE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    {
        CacheBlockRef hkv = host.AcquireBlock(0);
        ASSERT_TRUE(hkv);
        coord.Host().CacheHostBlock(hkv, KeyOf(hashes[0], 0),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 0,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
        CacheBlockRef hstate = host.AcquireBlock(1);
        ASSERT_TRUE(hstate);
        coord.Host().CacheHostBlock(hstate, KeyOf(hashes[1], 1),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = 1,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    // Keep both KV pages [P0, P1] on Device while leaving P1's State only on Host.
    ASSERT_TRUE(coord.GroupPrefixIndex(1).Invalidate(device, KeyOf(hashes[1], 1)));
    ASSERT_TRUE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[0], 0)));
    ASSERT_TRUE(coord.GroupPrefixIndex(0).Contains(device, KeyOf(hashes[1], 0)));
    ASSERT_FALSE(coord.GroupPrefixIndex(1).Contains(device, KeyOf(hashes[1], 1)));

    const auto& prober = std::as_const(coord).Prober();
    const auto& store = std::as_const(coord).Store();
    const PromptPrefix prompt{.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 2 * kPageTokens};
    const auto keys = prober.PreparePrefixKeys(hashes);
    {
        const PrefixProbe::Tier dev_probe = prober.ProbeTier(prompt, *keys, store.MatchOrder(), /*claim_partial=*/true);
        const auto host_suffix = prober.ProbeHostSuffix(prompt, *keys, store.MatchOrder(), /*above_tokens=*/0,
                                                        /*extra_hits=*/nullptr, dev_probe);
        ASSERT_EQ(host_suffix.host.num_common_tokens, 2 * kPageTokens);
    }

    // Boundary 0 needs 1 KV slot; boundary 1 needs 1 KV + 1 State slot (fails).
    const std::array<std::uint32_t, 3> groups{0, 0, 1};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    const std::array<HostCache::HostSegmentRows, 2> boundaries{
        HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
        HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 3},
    };
    EXPECT_EQ(coord.Host().NumHostBoundariesThatFit(groups, buckets, boundaries), 1u);
    auto batch = coord.Host().AcquireHostBoundaries(groups, buckets, boundaries);
    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_TRUE(static_cast<bool>(batch.blocks[0]));
    EXPECT_FALSE(static_cast<bool>(batch.blocks[1]));
    EXPECT_FALSE(static_cast<bool>(batch.blocks[2]));
    EXPECT_FALSE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[0], 0)));
    EXPECT_TRUE(coord.Host().ContainsHostCachedBlock(KeyOf(hashes[1], 1)));

    // ProbeHostSuffix must still resume from P1's Host State checkpoint over
    // the complete Device KV prefix [P0, P1].
    const PrefixProbe::Tier dev_after = prober.ProbeTier(prompt, *keys, store.MatchOrder(), /*claim_partial=*/true);
    const auto suffix_after = prober.ProbeHostSuffix(prompt, *keys, store.MatchOrder(), /*above_tokens=*/0,
                                                     /*extra_hits=*/nullptr, dev_after);
    EXPECT_EQ(suffix_after.host.num_common_tokens, 2 * kPageTokens);
    EXPECT_EQ(prober.ProbePromptPrefix(prompt).host.num_common_tokens, 2 * kPageTokens);

    batch.blocks.clear();
    EXPECT_TRUE(coord.ClearCache());
}

TEST(SlruHostCache, RelocateSuspendedProtectedAndLeafEntryResumesAndDemotesCleanly) {
    // Regression test: relocating a pinned + suspended entry on a Host SLRU tier
    // must re-register `restoreAvailableSlru` (not plain `restoreAvailable`) so
    // releasing the pin restores both `suspended_demotion_nodes` and
    // `suspended_leaf_nodes`. Otherwise the next pin/suspend aborts in OnSuspend
    // and touching/demoting loses track of the entry.
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
    };
    BlockPool device{8, {1}};
    BlockPool host{4, {1}};  // 75% Protected cap = 3; 2 cached pages + 1 relocation dest fit cleanly.
    auto coord = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host,
                                 /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                 /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                 /*checkpoint_retention_requests=*/0);
    coord.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    const auto tokens = TokenRun(2 * kPageTokens, 60000);
    const auto hashes = HashPages(tokens);
    std::vector<BlockTable> tables(1);
    auto adm = AdmitForTest(coord, tables, 2 * kPageTokens);
    ASSERT_TRUE(adm.has_value());
    CacheCompletedBlocksForTest(coord, tables, hashes, adm->access_epoch, 0, 2 * kPageTokens,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    for (std::int32_t p = 0; p < 2; ++p) {
        CacheBlockRef hblk = host.AcquireBlock(0);
        ASSERT_TRUE(hblk);
        coord.Host().CacheHostBlock(hblk, KeyOf(hashes[static_cast<std::size_t>(p)]),
                                    PrefixCacheIndex::CachedBlockMetadata{
                                        .eviction = {.last_access_epoch = adm->access_epoch,
                                                     .logical_block_index = p,
                                                     .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    });
    }
    coord.Free(tables);
    ASSERT_TRUE(coord.ClearDeviceCache());

    PrefixCacheIndex& index = coord.GroupPrefixIndex(0);
    const CacheKey leaf_key = KeyOf(hashes[1]);

    // Promote Host leaf P1 to Protected (tier 1) so it lives in both
    // protected_demotion_order and host_leaf_order[1].
    coord.Host().TouchHostKeys(std::span{&leaf_key, 1}, /*promote_slru=*/true);
    ASSERT_EQ(index.SlruProtectedCount(host), 1);
    ASSERT_EQ(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier, 1u);

    const auto drain_host_leaves = [&]() {
        std::vector<CacheBlockLocation> leaves;
        PrefixCacheIndex::EvictionCursor cursor;
        std::vector<PrefixCacheIndex::EvictionCandidate> batch;
        const PrefixCacheIndex::EvictionRank max_rank{.slru_tier = 1,
                                                      .epoch = std::numeric_limits<std::uint64_t>::max()};
        while (index.NextHostLeafEvictionRank(host, cursor, max_rank, batch)) {
            for (const auto& c : batch) leaves.push_back(c.location);
            batch.clear();
        }
        return leaves;
    };

    // Pin P1, trigger lazy suspension (populates suspended_demotion_nodes and
    // suspended_leaf_nodes), relocate to a fresh Host block, then unpin.
    CacheBlockLocation loc_after_first_relocate{};
    {
        CacheBlockRef pin = index.Find(host, leaf_key);
        ASSERT_TRUE(pin);
        const CacheBlockLocation from = pin->Location();
        EXPECT_TRUE(drain_host_leaves().empty());

        CacheBlockRef dest = host.AcquireBlock(0);
        ASSERT_TRUE(dest);
        loc_after_first_relocate = dest->Location();
        index.Relocate(host, from, dest);
        // Drop dest and pin so P1 becomes unique and triggers restoreAvailableSlru.
    }

    // P1 must be restored to host_leaf_order[1] at its relocated location.
    EXPECT_EQ(drain_host_leaves(), (std::vector<CacheBlockLocation>{loc_after_first_relocate}));

    // Touching P1 after unpinning must cleanly rekey Protected + leaf indices.
    coord.Host().TouchHostKeys(std::span{&leaf_key, 1}, /*promote_slru=*/true);
    EXPECT_EQ(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier, 1u);

    // Re-pinning and re-suspending P1 must NOT abort on stale suspended entries.
    {
        CacheBlockRef pin_again = index.Find(host, leaf_key);
        ASSERT_TRUE(pin_again);
        EXPECT_TRUE(drain_host_leaves().empty());
    }
    EXPECT_EQ(drain_host_leaves(), (std::vector<CacheBlockLocation>{loc_after_first_relocate}));

    // Demoting oldest Protected must find and demote P1 cleanly to tier 0.
    const std::uint64_t demote_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coord);
    EXPECT_TRUE(index.DemoteOldestProtected(host, demote_epoch));
    EXPECT_EQ(index.SlruProtectedCount(host), 0);
    EXPECT_EQ(index.Inspect(host, leaf_key)->metadata.eviction.slru_tier, 0u);
    EXPECT_EQ(drain_host_leaves(), (std::vector<CacheBlockLocation>{loc_after_first_relocate}));

    // Also cover relocating a suspended Probationary (tier 0) Host leaf.
    CacheBlockLocation loc_after_second_relocate{};
    {
        CacheBlockRef pin_prob = index.Find(host, leaf_key);
        ASSERT_TRUE(pin_prob);
        EXPECT_TRUE(drain_host_leaves().empty());
        CacheBlockRef dest2 = host.AcquireBlock(0);
        ASSERT_TRUE(dest2);
        loc_after_second_relocate = dest2->Location();
        index.Relocate(host, loc_after_first_relocate, dest2);
    }
    EXPECT_EQ(drain_host_leaves(), (std::vector<CacheBlockLocation>{loc_after_second_relocate}));
    {
        CacheBlockRef pin_prob_again = index.Find(host, leaf_key);
        ASSERT_TRUE(pin_prob_again);
        EXPECT_TRUE(drain_host_leaves().empty());
    }
    EXPECT_EQ(drain_host_leaves(), (std::vector<CacheBlockLocation>{loc_after_second_relocate}));

    EXPECT_TRUE(coord.ClearCache());
}

}  // namespace
}  // namespace test
}  // namespace tokenspeed
