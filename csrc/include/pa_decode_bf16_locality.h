// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace pa_q1 {

constexpr int kRequiredCUs   = 256;
constexpr int kHeads         = 4;
constexpr int kBytesPerHead  = 16384;
constexpr int kPlanes        = 2 * kHeads;
constexpr int kSurveyReaders = 8;
constexpr int kLines         = 8;
constexpr int kSamples       = kPlanes * kLines * kSurveyReaders;
constexpr int kSurveyPages   = 32768;
constexpr int kMaxShards     = 32;
constexpr int kWaveSize      = 32;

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

} // namespace pa_q1
