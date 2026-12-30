/*
 * Copyright 2026 Feifan He for CodeWeavers
 * Copyright 2026 Marc-Aurel Zent for CodeWeavers
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA 02110-1301, USA
 */

#include "config/config.hpp"
#include "dxmt_command_queue.hpp"
#include "Metal.hpp"
#include "dxmt_statistics.hpp"
#include "util_env.hpp"
#include "util_win32_compat.h"
#include <atomic>

#define ASYNC_ENCODING 1

namespace dxmt {

void *
CommandChunk::allocate_cpu_heap(size_t size, size_t alignment) {
  return queue->AllocateCommandData(size, alignment);
}

CommandQueue::CommandQueue(WMT::Device device) :
    completion_monitor_(WMTCompletionMonitor_create()),
    encodeThread([this]() { this->EncodingThread(); }),
    finishThread([this]() { this->WaitForFinishThread(); }),
    device(device),
    commandQueue(device.newCommandQueue(kCommandChunkCount)),
    shared_event_listener(SharedEventListener_create()),
    event_listener_thread([this]() { SharedEventListener_start(this->shared_event_listener); }),
    staging_allocator({
        device, WMTResourceOptionCPUCacheModeWriteCombined | WMTResourceHazardTrackingModeUntracked |
#ifndef __i386__
                    (device.hasUnifiedMemory() ? WMTResourceStorageModeShared : WMTResourceStorageModeManaged),
#else
                    WMTResourceStorageModeManaged,
#endif
        false
    }),
    copy_temp_allocator({device, WMTResourceHazardTrackingModeUntracked | WMTResourceStorageModePrivate}),
    argbuf_allocator({
        device,
        WMTResourceHazardTrackingModeUntracked | WMTResourceCPUCacheModeWriteCombined | WMTResourceStorageModeShared
    }),
    cpu_command_allocator({}),
    reftracker_storage_allocator({}),
    cmd_library(device),
    argument_encoding_ctx(*this, device, cmd_library),
    initializer(device),
    counter_pool(device) {
  for (unsigned i = 0; i < kCommandChunkCount; i++) {
    auto &chunk = chunks[i];
    chunk.queue = this;
    chunk.reset();
  };
  event = device.newSharedEvent();
  if (residency_mgr_.init(device, commandQueue, 1024)) {
    staging_allocator.attachResidencySet(&residency_mgr_);
    copy_temp_allocator.attachResidencySet(&residency_mgr_);
    argbuf_allocator.attachResidencySet(&residency_mgr_);
    argument_encoding_ctx.attachResidencySet(&residency_mgr_);
  }
  argument_encoding_ctx.initM4Backend();

  int max_lat_opt = Config::getInstance().getOption<int>("dxmt.maxFrameLatency", 0);
  if (max_lat_opt >= 1 && max_lat_opt <= 8) {
    max_latency_.store((uint32_t)max_lat_opt, std::memory_order_release);
    max_latency_config_override_ = true;
  }

  std::string env = env::getEnvVar("DXMT_CAPTURE_FRAME");

  if (!env.empty()) {
    try {
      capture_state.scheduleNextFrameCapture(std::stoull(env));
    } catch (const std::invalid_argument &) {
    }
  }
}

CommandQueue::~CommandQueue() {
  TRACE("Destructing command queue");
  stopped.store(true, std::memory_order_release);
  ready_for_encode++;
  ready_for_encode.notify_one();
  encodeThread.join();
  ready_for_commit.notify_one();
  finishThread.join();
  argument_encoding_ctx.shutdownM4Backend();
  residency_mgr_.shutdown();
  if (completion_monitor_) {
    WMTCompletionMonitor_destroy(completion_monitor_);
    completion_monitor_ = NULL_OBJECT_HANDLE;
  }
  SharedEventListener_destroy(shared_event_listener);
  for (unsigned i = 0; i < kCommandChunkCount; i++) {
    auto &chunk = chunks[i];
    chunk.reset();
  };
  event_listener_thread.join();
  TRACE("Destructed command queue");
}

void
CommandQueue::CommitCurrentChunk() {
  auto chunk_id = ready_for_encode.load(std::memory_order_relaxed);
  auto &chunk = chunks[chunk_id % kCommandChunkCount];
  chunk.chunk_id = chunk_id;
  chunk.chunk_event_id = GetNextEventSeqId();
  chunk.frame_ = frame_count;
  chunk.resource_initializer_event_id = initializer.flushToWait();
  auto& statistics = CurrentFrameStatistics();
  statistics.command_buffer_count++;
#if ASYNC_ENCODING
  ready_for_encode.fetch_add(1, std::memory_order_release);
  ready_for_encode.notify_one();

  auto t0 = clock::now();
  chunk_ongoing.wait(kCommandChunkCount - 1, std::memory_order_acquire);
  chunk_ongoing.fetch_add(1, std::memory_order_relaxed);
  auto t1 = clock::now();
  statistics.commit_interval += (t1 - t0);

#else
  CommitChunkInternal(chunk, ready_for_encode.fetch_add(1, std::memory_order_relaxed));
#endif

  cpu_command_allocator.free_blocks(cpu_coherent.signaledValue());
}

void
CommandQueue::CommitChunkInternal(CommandChunk &chunk, uint64_t seq) {

  auto pool = WMT::MakeAutoreleasePool();

  switch (capture_state.getNextAction(chunk.frame_)) {
  case CaptureState::NextAction::StartCapture: {
    WMTCaptureInfo info;
    auto capture_mgr = WMT::CaptureManager::sharedCaptureManager();
    info.capture_object = device;
    info.destination = WMTCaptureDestinationGPUTraceDocument;
    char filename[1024];
    std::time_t now;
    std::time(&now);
    std::strftime(filename, 1024, "_%H'%M'%S_%m-%d-%y.gputrace", std::localtime(&now));
    auto fileUrl = env::getUnixPath(env::getExeBaseName() + "_F." + std::to_string(chunk.frame_) + filename);
    WARN("A new capture will be saved to ", fileUrl);
    info.output_url.set(fileUrl.c_str());

    capture_mgr.startCapture(info);
    break;
  }
  case CaptureState::NextAction::StopCapture: {
    auto capture_mgr = WMT::CaptureManager::sharedCaptureManager();
    capture_mgr.stopCapture();
    break;
  }
  case CaptureState::NextAction::Nothing: {
    if (capture_state.shouldCaptureNextFrame()) {
      capture_state.scheduleNextFrameCapture(chunk.frame_ + 1);
    }
    break;
  }
  }

  if (argument_encoding_ctx.m4BackendEnabled()) {
    chunk.attached_cmdbuf = WMT::CommandBuffer{NULL_OBJECT_HANDLE};
    WMT::CommandBuffer legacy_cmdbuf{NULL_OBJECT_HANDLE};
    argument_encoding_ctx.setPendingInitEvent(
        chunk.resource_initializer_event_id ? initializer.event().handle : NULL_OBJECT_HANDLE,
        chunk.resource_initializer_event_id
    );
    argument_encoding_ctx.setCompletionMonitor(completion_monitor_, seq);
    chunk.encode(legacy_cmdbuf, this->argument_encoding_ctx);
    chunk.mailbox_tickets = this->argument_encoding_ctx.takeMailboxTickets();
    chunk.present_completions = this->argument_encoding_ctx.takePresentCompletions();
    chunk.mixed_m4_legacy = !argument_encoding_ctx.lastFlushUsedPureM4() && (chunk.attached_cmdbuf.handle != NULL_OBJECT_HANDLE);
    if (!argument_encoding_ctx.lastFlushUsedPureM4()) {
      if (chunk.attached_cmdbuf.handle) {
        if (completion_monitor_)
          chunk.attached_cmdbuf.addCompletionMonitor(completion_monitor_, seq);
        residency_mgr_.flush();
        chunk.attached_cmdbuf.commit();
      }
    }
  } else {
    auto cmdbuf = commandQueue.commandBuffer();
    argument_encoding_ctx.setPendingInitEvent(NULL_OBJECT_HANDLE, 0);
    argument_encoding_ctx.setCompletionMonitor(NULL_OBJECT_HANDLE, 0);
    if (chunk.resource_initializer_event_id) {
      cmdbuf.encodeWaitForEvent(initializer.event(), chunk.resource_initializer_event_id);
    }
    chunk.encode(cmdbuf, this->argument_encoding_ctx);
    chunk.mailbox_tickets = this->argument_encoding_ctx.takeMailboxTickets();
    chunk.present_completions = this->argument_encoding_ctx.takePresentCompletions();
    if (completion_monitor_) {
      cmdbuf.addCompletionMonitor(completion_monitor_, seq);
    }
    residency_mgr_.flush();
    cmdbuf.commit();
  }

  ready_for_commit.fetch_add(1, std::memory_order_release);
  ready_for_commit.notify_one();
}

uint32_t
CommandQueue::EncodingThread() {
#if ASYNC_ENCODING
  env::setThreadName("dxmt-encode-thread");
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
  uint64_t internal_seq = 1;
  while (!stopped.load()) {
    ready_for_encode.wait(internal_seq, std::memory_order_acquire);
    if (stopped.load())
      break;
    // perform...
    auto &chunk = chunks[internal_seq % kCommandChunkCount];
    CommitChunkInternal(chunk, internal_seq);
    internal_seq++;
  }
  TRACE("encoder thread gracefully terminates");
#endif
  return 0;
}

uint32_t
CommandQueue::WaitForFinishThread() {
  env::setThreadName("dxmt-finish-thread");
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
  uint64_t retire_seq = 1;
  std::array<uint64_t, kCommandChunkCount> completed_seq = {};
  std::array<uint32_t, kCommandChunkCount> completed_status = {};
  std::array<uint64_t, kCommandChunkCount> completed_gpu_dur_ns = {};
  std::array<uint64_t, kCommandChunkCount> completed_gpu_end_ns = {};
  uint64_t acc_gpu_frame_id = ~0ull;
  uint64_t acc_gpu_dur_ns = 0;
  uint64_t acc_gpu_end_ns = 0;
  uint64_t prev_m4_gpu_ns_total = 0;
  bool overflow_recovery = false;
  static const bool fetch_cmdbuf_logs = []() {
    auto v = env::getEnvVar("DXMT_METAL_LOGS");
    return !v.empty() && v != "0";
  }();
  std::array<WMTCompletionRecord, 16> batch = {};

  auto publish_frame_gpu = [&](uint64_t dur, uint64_t end_ns) {
    if (dur == 0)
      return;
    last_gpu_duration_ns_.store(dur, std::memory_order_relaxed);
    if (end_ns > 0)
      last_gpu_end_ns_.store(end_ns, std::memory_order_relaxed);
    uint64_t prev = ewma_gpu_duration_ns_.load(std::memory_order_relaxed);
    uint64_t next = prev == 0 ? dur : (prev * 7 + dur) / 8;
    ewma_gpu_duration_ns_.store(next, std::memory_order_relaxed);
    last_gpu_seq_.fetch_add(1, std::memory_order_release);
  };

  auto complete_chunk_immediate = [](CommandChunk &chunk, uint32_t status) {
    if (status == WMTCommandBufferStatusError) {
      if (chunk.attached_cmdbuf)
        ERR("Device error at frame ", chunk.frame_, ": ", chunk.attached_cmdbuf.error().description().getUTF8String());
      else
        ERR("Device error at frame ", chunk.frame_, " (Metal 4 command buffer)");
    } else {
      for (auto &ticket : chunk.mailbox_tickets) {
        if (ticket.valid())
          ticket.presenter->publishMailboxFrame(ticket.slot, ticket.seq, std::move(ticket.external_alloc));
      }
    }
    chunk.mailbox_tickets.clear();
    for (auto &pc : chunk.present_completions) {
      if (pc.semaphore)
        ReleaseSemaphore((HANDLE)pc.semaphore, 1, nullptr);
      if (pc.swapchain_fence)
        pc.swapchain_fence->signal(pc.swapchain_frame_id);
    }
    chunk.present_completions.clear();
  };

  auto retire_in_order = [&]() {
    while (completed_seq[retire_seq % kCommandChunkCount] == retire_seq) {
      size_t slot = retire_seq % kCommandChunkCount;
      auto &chunk = chunks[slot];
      if (acc_gpu_frame_id != ~0ull && chunk.frame_ != acc_gpu_frame_id && acc_gpu_dur_ns > 0) {
        publish_frame_gpu(acc_gpu_dur_ns, acc_gpu_end_ns);
        acc_gpu_dur_ns = 0;
        acc_gpu_end_ns = 0;
        acc_gpu_frame_id = ~0ull;
      }
      if (auto m4b = argument_encoding_ctx.m4BackendHandle(); m4b != NULL_OBJECT_HANDLE) {
        if (chunk.mixed_m4_legacy) {
          struct WMT4BackendInfo m4info{};
          WMT4Backend_getInfo(m4b, &m4info);
          if (m4info.gpu_ns_total >= prev_m4_gpu_ns_total) {
            uint64_t delta_m4_ns = m4info.gpu_ns_total - prev_m4_gpu_ns_total;
            if (delta_m4_ns < 5000000000ull)
              completed_gpu_dur_ns[slot] += delta_m4_ns;
          }
          prev_m4_gpu_ns_total = m4info.gpu_ns_total;
        } else {
          struct WMT4BackendInfo m4info{};
          WMT4Backend_getInfo(m4b, &m4info);
          if (m4info.gpu_ns_total > prev_m4_gpu_ns_total)
            prev_m4_gpu_ns_total = m4info.gpu_ns_total;
        }
      }
      chunk.mixed_m4_legacy = false;
      if (completed_gpu_dur_ns[slot] > 0) {
        acc_gpu_frame_id = chunk.frame_;
        acc_gpu_dur_ns += completed_gpu_dur_ns[slot];
        if (completed_gpu_end_ns[slot] > acc_gpu_end_ns)
          acc_gpu_end_ns = completed_gpu_end_ns[slot];
        completed_gpu_dur_ns[slot] = 0;
        completed_gpu_end_ns[slot] = 0;
      }
      if ((fetch_cmdbuf_logs || completed_status[slot] == WMTCommandBufferStatusError) &&
          chunk.attached_cmdbuf && chunk.attached_cmdbuf.logs()) {
        for (auto &log : chunk.attached_cmdbuf.logs().elements()) {
          ERR("Frame ", chunk.frame_, ": ", log.description().getUTF8String());
        }
      }
      completed_status[slot] = 0;
      if (chunk.signal_frame_latency_fence_ != ~0ull) {
        if (acc_gpu_frame_id == chunk.frame_ && acc_gpu_dur_ns > 0) {
          publish_frame_gpu(acc_gpu_dur_ns, acc_gpu_end_ns);
          acc_gpu_dur_ns = 0;
          acc_gpu_end_ns = 0;
          acc_gpu_frame_id = ~0ull;
        }
        frame_latency_fence_.signal(chunk.signal_frame_latency_fence_);
      }

      chunk.reset();
      cpu_coherent.signal(retire_seq);
      chunk_ongoing.fetch_sub(1, std::memory_order_release);
      chunk_ongoing.notify_one();

      staging_allocator.free_blocks(retire_seq);
      copy_temp_allocator.free_blocks(retire_seq);
      argbuf_allocator.free_blocks(retire_seq);

      retire_seq++;
    }
  };

  for (;;) {
    uint64_t submitted = ready_for_commit.load(std::memory_order_acquire);
    if (stopped.load(std::memory_order_acquire) && retire_seq >= submitted)
      break;

    if (completion_monitor_) {
      uint32_t wait_ms = overflow_recovery ? 2 : 20;
      uint32_t n = WMTCompletionMonitor_wait(completion_monitor_, batch.data(), (uint32_t)batch.size(), wait_ms);
      for (uint32_t i = 0; i < n; i++) {
        const auto &rec = batch[i];
        if (rec.reserved & WMT_COMPLETION_FLAG_OVERFLOW)
          overflow_recovery = true;
        if (rec.seq < retire_seq)
          continue;
        size_t slot = rec.seq % kCommandChunkCount;
        if (rec.gpu_end_ns > rec.gpu_start_ns) {
          completed_gpu_dur_ns[slot] = rec.gpu_end_ns - rec.gpu_start_ns;
          completed_gpu_end_ns[slot] = rec.gpu_end_ns;
        } else {
          completed_gpu_dur_ns[slot] = 0;
          completed_gpu_end_ns[slot] = 0;
        }
        auto &chunk = chunks[slot];
        complete_chunk_immediate(chunk, rec.status);
        completed_seq[slot] = rec.seq;
        completed_status[slot] = rec.status;
      }
      if (overflow_recovery) {
        submitted = ready_for_commit.load(std::memory_order_acquire);
        bool any_pending = false;
        for (uint64_t s = retire_seq; s < submitted; s++) {
          size_t slot = s % kCommandChunkCount;
          if (completed_seq[slot] == s)
            continue;
          auto &chunk = chunks[slot];
          if (!chunk.attached_cmdbuf)
            continue;
          uint32_t st = (uint32_t)chunk.attached_cmdbuf.status();
          if (st >= WMTCommandBufferStatusCompleted) {
            complete_chunk_immediate(chunk, st);
            completed_seq[slot] = s;
            completed_status[slot] = st;
          } else {
            any_pending = true;
          }
        }
        if (!any_pending)
          overflow_recovery = false;
      }
      retire_in_order();
    } else {
      ready_for_commit.wait(retire_seq, std::memory_order_acquire);
      if (stopped.load(std::memory_order_acquire) && retire_seq >= ready_for_commit.load(std::memory_order_acquire))
        break;
      auto &chunk = chunks[retire_seq % kCommandChunkCount];
      if (chunk.attached_cmdbuf.status() <= WMTCommandBufferStatusScheduled)
        chunk.attached_cmdbuf.waitUntilCompleted();
      uint32_t st = (uint32_t)chunk.attached_cmdbuf.status();
      complete_chunk_immediate(chunk, st);
      completed_seq[retire_seq % kCommandChunkCount] = retire_seq;
      retire_in_order();
    }
  }
  TRACE("finishing thread gracefully terminates");
  return 0;
}

void CommandQueue::Retain(uint64_t seq, Allocation* allocation) {
  auto &chunk = chunks[seq % kCommandChunkCount];
  auto &tracker = chunk.ref_tracker;
  constexpr size_t block_size = decltype(reftracker_storage_allocator)::block_size;
  while (unlikely(!tracker.track(allocation))) {
    auto [temp_buffer, _] = reftracker_storage_allocator.allocate(seq, cpu_coherent.signaledValue(), block_size, 1);
    tracker.addStorage(temp_buffer.ptr, block_size);
  }
};

} // namespace dxmt
