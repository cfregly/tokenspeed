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

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "utils.h"

namespace tokenspeed {

// Counts distinct LCM parents of one BlockPool without scanning request
// tables, and optionally tracks the dense set of bound parents with zero live
// ParentRefs (the only bound parents that can ever be fully evictable). Each
// bound table slot owns a ParentRef, as does each primary_tier=Host slot
// retained by a retraction image. A parent stays active until the last such
// reference drops.
class ActiveParents {
public:
    enum class InactiveBoundTracking : std::uint8_t {
        kDisabled,
        kEnabled,
    };

    explicit ActiveParents(BlockPool& pool, InactiveBoundTracking tracking = InactiveBoundTracking::kDisabled)
        : pool_{&pool},
          refs_(static_cast<std::size_t>(pool.NumLcmBlocks()) + 1, 0),
          track_inactive_bound_{tracking == InactiveBoundTracking::kEnabled} {
        if (track_inactive_bound_) {
            inactive_bound_pos_.assign(static_cast<std::size_t>(pool.NumLcmBlocks()) + 1, -1);
            inactive_bound_.reserve(static_cast<std::size_t>(pool.NumLcmBlocks()));
            for (std::int32_t i = 0; i < pool.NumLcmBlocks(); ++i) {
                const std::int32_t parent_id = i + 1;
                if (pool.IsParentBound(parent_id)) {
                    addInactiveBound(parent_id);
                }
            }
            lifecycle_observer_.Attach(pool, &onParentBound, &onParentUnbound, this);
        }
    }
    ActiveParents(const ActiveParents&) = delete;
    ActiveParents& operator=(const ActiveParents&) = delete;
    ActiveParents(ActiveParents&&) = delete;
    ActiveParents& operator=(ActiveParents&&) = delete;
    ~ActiveParents() noexcept = default;

    // Distinct LCM parents with at least one live ParentRef.
    std::int32_t Count() const noexcept { return num_active_; }
    bool AnyActive() const noexcept { return num_active_ != 0; }
    bool IsActive(std::int32_t lcm_block_id) const noexcept {
        return lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) < refs_.size() &&
               refs_[static_cast<std::size_t>(lcm_block_id)] > 0;
    }
    bool TracksInactiveBound() const noexcept { return track_inactive_bound_; }
    // Bound LCM parents of the observed pool with zero live ParentRefs.
    // Requires InactiveBoundTracking::kEnabled.
    std::span<const std::int32_t> InactiveBoundParents() const noexcept {
        FatalCheck(track_inactive_bound_, "InactiveBoundParents requires InactiveBoundTracking::kEnabled");
        return inactive_bound_;
    }

private:
    friend class ParentRef;

    static void onParentBound(void* context, std::int32_t lcm_block_id) noexcept {
        auto* self = static_cast<ActiveParents*>(context);
        if (self->refs_[static_cast<std::size_t>(lcm_block_id)] == 0) {
            self->addInactiveBound(lcm_block_id);
        }
    }

    static void onParentUnbound(void* context, std::int32_t lcm_block_id) noexcept {
        static_cast<ActiveParents*>(context)->removeInactiveBound(lcm_block_id);
    }

    void addInactiveBound(std::int32_t lcm_block_id) noexcept {
        FatalCheck(lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) < inactive_bound_pos_.size(),
                   "LCM block id is outside the counted pool");
        std::int32_t& pos = inactive_bound_pos_[static_cast<std::size_t>(lcm_block_id)];
        if (pos != -1) {
            return;
        }
        pos = static_cast<std::int32_t>(inactive_bound_.size());
        inactive_bound_.push_back(lcm_block_id);
    }

    void removeInactiveBound(std::int32_t lcm_block_id) noexcept {
        FatalCheck(lcm_block_id > 0 && static_cast<std::size_t>(lcm_block_id) < inactive_bound_pos_.size(),
                   "LCM block id is outside the counted pool");
        std::int32_t& pos = inactive_bound_pos_[static_cast<std::size_t>(lcm_block_id)];
        if (pos == -1) {
            return;
        }
        const std::int32_t last_id = inactive_bound_.back();
        inactive_bound_[static_cast<std::size_t>(pos)] = last_id;
        inactive_bound_pos_[static_cast<std::size_t>(last_id)] = pos;
        inactive_bound_.pop_back();
        pos = -1;
    }

    // The pool whose parents are counted; a bound table holds its blocks only.
    const BlockPool* pool_;
    // refs_[id]: live ParentRefs to LCM parent `id`.
    std::vector<std::uint32_t> refs_;
    std::int32_t num_active_{0};
    bool track_inactive_bound_{false};
    // Dense list of bound parents with refs_[id] == 0 and 1-indexed positions
    // (-1 when absent). Allocated and reserved only when `track_inactive_bound_`
    // is enabled so large Host pools pay zero memory or callback overhead.
    std::vector<std::int32_t> inactive_bound_;
    std::vector<std::int32_t> inactive_bound_pos_;
    // Declared last so it detaches before vectors are destroyed.
    BlockPool::ParentLifecycleObserver lifecycle_observer_;
};

// One slot's share in its block's LCM parent: the parent counts as active in
// `parents` while this lives. Empty for a null slot or an unbound table.
class ParentRef {
public:
    ParentRef() noexcept = default;
    ParentRef(ActiveParents* parents, const CacheBlockRef& block) noexcept {
        if (parents != nullptr && block) {
            FatalCheck(&block->OwnerPool() == parents->pool_, "a bound table holds a block of another pool");
            parents_ = parents;
            location_ = block->Location();
            retain();
        }
    }
    ParentRef(const ParentRef& other) noexcept : parents_{other.parents_}, location_{other.location_} { retain(); }
    ParentRef(ParentRef&& other) noexcept
        : parents_{std::exchange(other.parents_, nullptr)}, location_{std::exchange(other.location_, {})} {}
    ParentRef& operator=(ParentRef other) noexcept {
        std::swap(parents_, other.parents_);
        std::swap(location_, other.location_);
        return *this;
    }
    ~ParentRef() {
        if (parents_ == nullptr) {
            return;
        }
        FatalCheck(
            location_.lcm_block_id > 0 && static_cast<std::size_t>(location_.lcm_block_id) < parents_->refs_.size(),
            "LCM block id is outside the counted pool");
        std::uint32_t& count = parents_->refs_[static_cast<std::size_t>(location_.lcm_block_id)];
        FatalCheck(count > 0, "a ParentRef outlived its parent's count");
        if (--count == 0) {
            --parents_->num_active_;
            if (parents_->track_inactive_bound_ && parents_->pool_->IsParentBound(location_.lcm_block_id)) {
                parents_->addInactiveBound(location_.lcm_block_id);
            }
        }
    }

private:
    void retain() noexcept {
        if (parents_ == nullptr) {
            return;
        }
        FatalCheck(
            location_.lcm_block_id > 0 && static_cast<std::size_t>(location_.lcm_block_id) < parents_->refs_.size(),
            "LCM block id is outside the counted pool");
        if (parents_->refs_[static_cast<std::size_t>(location_.lcm_block_id)]++ == 0) {
            ++parents_->num_active_;
            if (parents_->track_inactive_bound_) {
                parents_->removeInactiveBound(location_.lcm_block_id);
            }
        }
    }

    ActiveParents* parents_{nullptr};
    CacheBlockLocation location_{};
};

}  // namespace tokenspeed
