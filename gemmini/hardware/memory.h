#pragma once
#include "memory_system.h"
#include "json.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using json = nlohmann::json;
using u64 = uint64_t;
using Callback = std::function<void()>;
struct Segment { u64 address, bytes; };
struct Transfer {
    std::vector<Segment> segments;
    size_t segment = 0;
    u64 offset = 0, remaining = 0, admitted = 0, completed = 0, started = 0;
    bool write = false, done = false;
    u64 trace_index = 0;
    std::string tag;
    Callback callback;
};
using Job = std::shared_ptr<Transfer>;

struct TrafficStats {
    u64 requests = 0, completed = 0, rejected = 0, latency_sum = 0;
    std::map<u64, u64> latencies;
};

// One physical memory system. All clients arbitrate into its finite controller
// queues; callbacks are the only way to satisfy dependent work.
class Memory {
    struct Pending { Job job; u64 admitted; };
    std::unique_ptr<dramsim3::MemorySystem> dram;
    std::unordered_map<u64, Pending> pending;
    std::multimap<u64, u64> ideal_returns;
    std::deque<Job> ready;
    double credits = 0;
    int quantum_count = 0;
public:
    u64 cycle = 0, max_outstanding_seen = 0;
    double tck, rate;
    int limit, quantum;
    bool detailed;
    std::map<std::string, TrafficStats> stats;
    std::vector<u64> channel_requests;
    std::unique_ptr<dramsim3::Config> mapping;

    Memory(const std::string& config, const std::string& output,
           bool use_dram, double gbps, int inflight, int burst_quantum)
        : limit(inflight), quantum(burst_quantum), detailed(use_dram) {
        std::filesystem::create_directories(output);
        mapping.reset(new dramsim3::Config(config, output));
        tck = mapping->tCK;
        rate = gbps * tck / 64.;
        channel_requests.resize(mapping->channels);
        if (mapping->BL * mapping->bus_width / 8 != 64)
            throw std::runtime_error("Only 64-byte DRAM bursts are supported");
        if (detailed) dram.reset(new dramsim3::MemorySystem(config, output,
            [this](u64 a) { finish(a, false); }, [this](u64 a) { finish(a, true); }));
    }
    Job submit(std::vector<Segment> segments, bool write, const std::string& tag,
               Callback callback = {}) {
        auto j = std::make_shared<Transfer>();
        j->segments = std::move(segments); j->write = write;
        j->tag = tag; j->callback = std::move(callback); j->started = cycle;
        for (auto s : j->segments) {
            if (s.address % 64 || s.bytes % 64)
                throw std::runtime_error("Unaligned DMA descriptor");
            j->remaining += s.bytes / 64;
        }
        if (!j->remaining) {
            j->done = true;
            if (j->callback) j->callback();
        } else ready.push_back(j);
        return j;
    }
    void finish(u64 address, bool write) {
        auto it = pending.find((address << 1) | write);
        if (it == pending.end()) throw std::runtime_error("Unknown/duplicate DRAM callback");
        auto j = it->second.job;
        auto latency = cycle - it->second.admitted;
        auto& s = stats[j->tag];
        ++s.completed; s.latency_sum += latency; ++s.latencies[latency];
        pending.erase(it);
        if (++j->completed == j->remaining) {
            j->done = true;
            if (j->callback) j->callback();
        }
    }
    void tick() {
        // Cap credits: idle periods must not create unrealistically wide DMA bursts.
        credits = std::min(credits + rate, std::max(1., rate * 2));
        int tries = 0;
        while (credits >= 1 && !ready.empty() && int(pending.size()) < limit &&
               tries < int(ready.size())) {
            auto j = ready.front();
            auto a = j->segments[j->segment].address + j->offset;
            // Serialize identical addresses, including read-after-write. This
            // also prevents DRAMsim3's merging from losing transaction identity.
            bool blocked = pending.count(a << 1) || pending.count((a << 1) | 1);
            if (blocked || (dram && !dram->WillAcceptTransaction(a, j->write))) {
                ++stats[j->tag].rejected;
                ready.pop_front(); ready.push_back(j); quantum_count = 0; ++tries;
                continue;
            }
            pending.emplace((a << 1) | j->write, Pending{j, cycle});
            ++stats[j->tag].requests;
            ++channel_requests.at(mapping->AddressMapping(a).channel);
            max_outstanding_seen = std::max<u64>(max_outstanding_seen, pending.size());
            if (dram) {
                if (!dram->AddTransaction(a, j->write)) throw std::runtime_error("Rejected accepted DMA");
            } else ideal_returns.emplace(cycle + u64(std::ceil(30. / tck)), (a << 1) | j->write);
            credits -= 1; tries = 0; ++j->admitted;
            j->offset += 64;
            if (j->offset == j->segments[j->segment].bytes) {
                j->offset = 0; ++j->segment;
            }
            if (j->admitted == j->remaining) { ready.pop_front(); quantum_count = 0; }
            else if (++quantum_count >= quantum) {
                ready.pop_front(); ready.push_back(j); quantum_count = 0;
            }
        }
        if (dram) dram->ClockTick();
        else while (!ideal_returns.empty() && ideal_returns.begin()->first <= cycle) {
            auto key = ideal_returns.begin()->second;
            ideal_returns.erase(ideal_returns.begin()); finish(key >> 1, key & 1);
        }
        ++cycle;
    }
    bool idle() const { return pending.empty() && ready.empty(); }
    void print() { if (dram) dram->PrintStats(); }
    json summary() const {
        json j;
        j["cycles"] = cycle; j["max_outstanding"] = max_outstanding_seen;
        j["channel_requests"] = channel_requests;
        for (const auto& [name, s] : stats) {
            u64 cumulative = 0, p99 = 0;
            for (auto [lat, n] : s.latencies) {
                cumulative += n;
                if (cumulative >= (s.completed * 99 + 99) / 100) { p99 = lat; break; }
            }
            j["traffic"][name] = {{"bytes", s.requests * 64}, {"completed", s.completed},
                {"admitted", s.requests}, {"blocked_attempts", s.rejected},
                {"mean_latency_ns", s.completed ? s.latency_sum * tck / s.completed : 0},
                {"p99_latency_ns", p99 * tck}};
        }
        return j;
    }
};

// Finite-QD NVMe -> host DRAM write -> host DRAM read -> PCIe ->
// device DRAM write. No data becomes cold-valid before the final callback.
// NVMe is a latency/bandwidth model, not an SSD flash-controller simulator.
class System {
    struct Refill { u64 address, bytes; Job completion; };
    std::deque<Refill> host_queue;
    std::multimap<u64, Callback> events;
    int host_active = 0;
    u64 ssd_link_free = 0, pcie_free = 0, host_cursor = 0;
public:
    Memory device, host;
    int host_qd;
    double nvme_gbps, pcie_gbps, nvme_latency_ns;
    json host_trace = json::array();
    double pcie_latency_ns;
    u64 host_bytes = 0, max_host_pending = 0, host_service_ns = 0;
    System(const json& c, const std::string& out)
      : device(c.at("dram_config"), out + "/device", c.value("detailed", true),
               c.value("dma_gbps", 128.), c.value("inflight", 256), c.value("quantum", 64)),
        host(c.at("host_dram_config"), out + "/host", c.value("detailed", true),
             32., 64, 64), host_qd(c.value("host_qd", 16)),
        nvme_gbps(c.value("nvme_gbps", 6.9)), pcie_gbps(c.value("pcie_gbps", 7.877)),
        nvme_latency_ns(c.value("nvme_latency_ns", 80000.)), pcie_latency_ns(c.value("pcie_latency_ns", 1000.)) {
        if (device.tck != host.tck) throw std::runtime_error("Host/device clocks must match in this runner");
    }
    u64 cycles(double ns) const { return u64(std::ceil(ns / device.tck)); }
    Job refill(u64 destination, u64 bytes) {
        auto completion = std::make_shared<Transfer>();
        completion->trace_index=host_trace.size();
        host_trace.push_back({{"bytes",bytes},{"destination",destination},{"queued",device.cycle}});
        host_queue.push_back({destination, bytes, completion});
        host_bytes += bytes;
        max_host_pending = std::max<u64>(max_host_pending, host_queue.size() + host_active);
        return completion;
    }
    void tick() {
        u64 now = device.cycle;
        while (!host_queue.empty() && host_active < host_qd) {
            auto r = host_queue.front(); host_queue.pop_front(); ++host_active;
            u64 start = now;
            host_trace[r.completion->trace_index]["start"]=now;
            auto ready = std::max(now + cycles(nvme_latency_ns), ssd_link_free);
            ssd_link_free = ready + cycles(r.bytes / nvme_gbps);
            // Separate host slots remain allocated until the device write drains.
            u64 host_address = (host_cursor++ % 1024) * (1ULL << 20);
            events.emplace(ssd_link_free, [this, r, host_address, start]() {
                host_trace[r.completion->trace_index]["nvme_done"]=device.cycle;
                host.submit({{host_address, r.bytes}}, true, "nvme_to_host", [this, r, host_address, start]() {
                    host_trace[r.completion->trace_index]["host_write_done"]=device.cycle;
                    host.submit({{host_address, r.bytes}}, false, "host_to_pcie", [this, r, start]() {
                        host_trace[r.completion->trace_index]["host_read_done"]=device.cycle;
                        pcie_free = std::max(device.cycle, pcie_free) + cycles(pcie_latency_ns + r.bytes / pcie_gbps);
                        events.emplace(pcie_free, [this, r, start]() {
                            host_trace[r.completion->trace_index]["pcie_done"]=device.cycle;
                            device.submit({{r.address, r.bytes}}, true, "refill", [this, r, start]() {
                                host_trace[r.completion->trace_index]["device_done"]=device.cycle;
                                r.completion->done = true; --host_active;
                                host_service_ns += u64((device.cycle - start) * device.tck);
                            });
                        });
                    });
                });
            });
        }
        while (!events.empty() && events.begin()->first <= now) {
            auto cb = std::move(events.begin()->second); events.erase(events.begin()); cb();
        }
        host.tick(); device.tick();
        if (device.cycle > 2000000000ULL) throw std::runtime_error("Simulation watchdog (2e9 cycles)");
    }
    bool all_done(const std::vector<Job>& jobs) const {
        return std::all_of(jobs.begin(), jobs.end(), [](const Job& j) { return j->done; });
    }
    void wait(const std::vector<Job>& jobs) { while (!all_done(jobs)) tick(); }
    void delay(u64 count) { auto end = device.cycle + count; while (device.cycle < end) tick(); }
    void drain() {
        while (!device.idle() || !host.idle() || !host_queue.empty() || host_active || !events.empty()) tick();
    }
};
