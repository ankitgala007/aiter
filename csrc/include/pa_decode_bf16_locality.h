// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace pa_q1 {

constexpr int kWorkers          = 256;
constexpr int kHeads            = 4;
constexpr int kBytesPerHead     = 16384;
constexpr int kPlanes           = 2 * kHeads;
constexpr int kSurveyReaders    = 8;
constexpr int kLines            = 8;
constexpr int kSamples          = kPlanes * kLines * kSurveyReaders;
constexpr int kSurveyPages      = 32768;
constexpr int kMaxShards        = 32;
constexpr int kWaveSize         = 32;
constexpr int kRingSlots        = 6;
constexpr int kReadersPerWorker = 2;
constexpr int kRecordVecs       = 4; // int4 vectors in a 64-byte worker record
constexpr int kScoreThreads     = 128;
constexpr int kChunks           = 4;
constexpr int kSibling          = 64;
constexpr int kMinRequests      = 4;
constexpr int kMinLocalPercent  = 95;
enum Policy
{
    Fixed = 0,
    Local = 1,
    Auto  = 2
};

// Only the cold survey touches KV. Dispatch can rotate, so return the actual
// XCC for each reader, not a domain inferred from blockIdx.
__global__ void sample_pages(const uint8_t* cache,
                             unsigned pages,
                             unsigned plane,
                             unsigned line,
                             unsigned* latency,
                             unsigned* location)
{
#if defined(__gfx1250__)
    if(threadIdx.x != 0)
        return;
    const unsigned shard = blockIdx.x / kSurveyReaders, reader = blockIdx.x % kSurveyReaders;
    const unsigned slot = (plane * kLines + line) * kSurveyReaders + reader;
    unsigned se;
    asm volatile("s_sendmsg_rtn_b32 %0, sendmsg(MSG_RTN_GET_SE_AID_ID)\n\t"
                 "s_wait_kmcnt 0"
                 : "=s"(se)::"memory");
    location[shard * kSamples + slot]   = (se >> 16) & 7;
    constexpr unsigned cache_line_bytes = 128;
    const unsigned offset =
        plane * kBytesPerHead + (line * kSurveyReaders + reader) * cache_line_bytes;
    constexpr unsigned batch = 8;
    const unsigned step      = gridDim.x / kSurveyReaders;
    for(unsigned base = shard; base < pages; base += batch * step)
    {
        // Drain stores outside the timed interval; batch results in registers.
        unsigned elapsed[batch];
        asm volatile("s_wait_storecnt 0" ::: "memory");
#pragma unroll
        for(unsigned i = 0; i < batch; ++i)
        {
            const unsigned p = base + i * step;
            if(p >= pages)
                break;
            const uint8_t* addr = cache + size_t(p) * kPlanes * kBytesPerHead + offset;
            uint64_t start, stop;
            unsigned sample;
            asm volatile("s_sendmsg_rtn_b64 %0, sendmsg(MSG_RTN_GET_REALTIME)\n\t"
                         "s_wait_kmcnt 0\n\t"
                         "global_load_b32 %2, %3, off\n\t"
                         "s_wait_loadcnt 0\n\t"
                         "s_sendmsg_rtn_b64 %1, sendmsg(MSG_RTN_GET_REALTIME)\n\t"
                         "s_wait_kmcnt 0"
                         : "=&s"(start), "=&s"(stop), "=&v"(sample)
                         : "v"(addr)
                         : "memory");
            elapsed[i] = unsigned(stop - start);
        }
#pragma unroll
        for(unsigned i = 0; i < batch; ++i)
        {
            const unsigned p = base + i * step;
            if(p >= pages)
                break;
            latency[size_t(p) * kSamples + slot] = elapsed[i];
        }
    }
#endif
}

// One block per (layer, logical worker). Weigh only the intersection of a
// split with each 256-token page. Unknowns count against the auto threshold.
__global__ void score_pages(const int* ptr,
                            const int4* work,
                            const int* pages,
                            unsigned count,
                            const int* colors,
                            unsigned capacity,
                            int4* scores)
{
    const unsigned w = blockIdx.x, t = threadIdx.x;
    colors += size_t(blockIdx.y) * capacity;
    int vote = 0, known = 0, total = 0, bad = 0;
    for(int i = ptr[w]; i < ptr[w + 1]; ++i)
    {
        const int4 kv        = work[2 * i + 1];
        const unsigned first = kv.x, last = kv.y;
        const unsigned end = (last + kChunks - 1) / kChunks;
        if(kv.x < 0 || kv.y <= kv.x || end > count)
        {
            bad = 1;
            continue;
        }
        total += last - first;
        for(unsigned j = first / kChunks + t; j < end; j += kScoreThreads)
        {
            const unsigned page = pages[j];
            if(page >= capacity)
            {
                bad = 1;
                continue;
            }
            const unsigned color = colors[page];
            if(color > 1)
                continue;
            const int chunks = min(kChunks * (j + 1), last) - max(kChunks * j, first);
            vote += color ? chunks : -chunks;
            known += chunks;
        }
    }
    for(int delta = kWaveSize / 2; delta; delta /= 2)
    {
        vote += __shfl_down(vote, delta, kWaveSize);
        known += __shfl_down(known, delta, kWaveSize);
        bad |= __shfl_down(bad, delta, kWaveSize);
    }
    __shared__ int4 waves[kScoreThreads / kWaveSize];
    if(t % kWaveSize == 0)
        waves[t / kWaveSize] = make_int4(vote, known, total, bad);
    __syncthreads();
    if(t == 0)
    {
        for(int i = 1; i < kScoreThreads / kWaveSize; ++i)
        {
            vote += waves[i].x;
            known += waves[i].y;
            bad |= waves[i].w;
        }
        scores[blockIdx.y * kWorkers + w] = make_int4(vote, known, total, bad);
    }
}

// One block per layer. Each pair (t,t^64) owns both head parities of the
// original worker, independent of which hardware domain claims a slot first.
__global__ void emit_pairs(const int4* scores,
                           const int4* records,
                           const int4* table,
                           int* info,
                           int batch,
                           int4* paired,
                           int4* paired_table,
                           int* selected,
                           int policy)
{
    const int w = threadIdx.x, layer = blockIdx.y;
    const int4 s  = scores[layer * kWorkers + w];
    const int bad = __syncthreads_or(s.w);
    // In Q1: items - split rows + split groups = scheduled requests.
    const int requests = info[2] - info[1] + info[3];
    const int64_t hits = (int64_t(s.y) + abs(s.x)) / 2;
    int64_t margin     = 100 * hits - int64_t(kMinLocalPercent) * s.z;
    __shared__ int64_t sums[kWorkers / kWaveSize];
    __shared__ int use_pair;
    for(int d = kWaveSize / 2; d; d /= 2)
        margin += __shfl_down(margin, d, kWaveSize);
    if(w % kWaveSize == 0)
        sums[w / kWaveSize] = margin;
    __syncthreads();
    if(w == 0)
    {
        int64_t sum = 0;
        for(auto value : sums)
            sum += value;
        use_pair        = !bad && (policy != Auto || (requests >= kMinRequests && sum >= 0));
        selected[layer] = use_pair;
        // All layers share the same page IDs and capacity. Invalid IDs must
        // suppress both readers, including the four-head fallback.
        if(bad && layer == 0)
            info[0] = 7;
    }
    if(layer == 0 && policy != Auto)
    {
        for(int i = w; i < batch; i += kWorkers)
        {
            int4 row = table[i];
            row.w *= kReadersPerWorker; // Two independent one-wave workgroups per merger.
            paired_table[i] = row;
        }
    }
    __syncthreads();
    const int first  = kReadersPerWorker * (w & ~(kSibling - 1)) + w % kSibling;
    const int parity = policy != Fixed && s.x > 0;
    for(int partner = 0; partner < kReadersPerWorker; ++partner)
    {
        const int slot = layer * kReadersPerWorker * kWorkers + first + partner * kSibling;
        int4* dst      = paired + kRecordVecs * slot;
        dst[0]         = records[kRecordVecs * w];
        int4 tail      = records[kRecordVecs * w + 1];
        tail.z         = parity ^ partner; // Record word 6: {0,2} or {1,3}.
        dst[1]         = tail;
        dst[2]         = bad ? make_int4(0, 0, 0, 0) : records[kRecordVecs * w + 2];
        // Negative worker selects stock on the auto object. Word 13 is a
        // two-arrival ticket reset by the second claimant on every launch.
        dst[3] = make_int4(policy == Auto && !use_pair ? -1 : w, 0, partner, -1);
    }
}

} // namespace pa_q1
