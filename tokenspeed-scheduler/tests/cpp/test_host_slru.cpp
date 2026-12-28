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
#include "cache/coordinator/eviction_policy.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_index.h"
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
        coordinator.Host().TouchHostKeys(std::span{&key, 1});
        EXPECT_LE(protected_weight(), 12);
    }
    EXPECT_EQ(protected_weight(), 8);
    for (const CacheKey& key : g1_keys) {
        coordinator.Host().TouchHostKeys(std::span{&key, 1});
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

    const auto run_policy = [&](PrefixCacheEvictionConfig policy) {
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

    const auto run_policy = [&](PrefixCacheEvictionConfig policy) {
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

    const auto run_policy = [&](PrefixCacheEvictionConfig policy) {
        const std::vector<CacheGroupSpec> specs{CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
        SharedL2Pool pool(specs, kPageTokens, {1}, kPoolBlocks, /*headroom_lcm_blocks=*/0,
                          /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0, policy);

        const auto write_keys = [&](SharedL2Pool::ClientId client, const std::vector<CacheKey>& keys) {
            const std::vector<std::int32_t> buckets(keys.size(), 0);
            const SharedL2Pool::Reservation res = pool.Reserve(client, keys, buckets);
            if (res.ticket != 0) {
                pool.Commit(client, res.ticket, {});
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
            write_keys(/*client=*/1, FullKeys(session_hashes[s]));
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
            write_keys(/*client=*/1, FullKeys(scan_hashes));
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

}  // namespace
}  // namespace test
}  // namespace tokenspeed
