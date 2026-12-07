#pragma once
#include "mm.h"
#include "memory.h"
#include <cstdlib>
#include <fstream>
#include <list>
#include <set>
#include <iostream>

// AXI adapter for an existing Verilated Rocket+Gemmini. Its memory requests,
// including CPU instruction/data traffic, use the same DRAMsim3 backend.
class mm_dycache_t final : public mm_t {
    struct Read {
        u64 addr, id, len, size, accepted;
        bool submitted = false, done = false;
        std::vector<mm_rresp_t> responses;
    };
    System sys;
    std::list<std::shared_ptr<Read>> waiting;
    u64 outstanding_reads = 0;
    std::queue<mm_rresp_t> reads;
    std::queue<u64> writes;
    struct Write { u64 addr, id; bool done=false; };
    std::list<std::shared_ptr<Write>> write_pending;
    std::shared_ptr<Write> current_write;
    u64 outstanding_writes=0, max_read_outstanding=0, max_write_outstanding=0;
    bool storing = false;
    struct Region { u64 base, bytes; std::string name; };
    std::vector<Region> regions;
    std::map<std::string,TrafficStats> axi_stats;
    std::set<u64> phase_read_lines, phase_write_lines;
    bool in_phase=false;
    std::string tag(u64 address, bool write) const {
        for(const auto& r:regions) if(address>=r.base && address-r.base<r.bytes)
            return "rtl_"+r.name+(write ? "_write" : "_read");
        return write ? "rtl_axi_write" : "rtl_axi_read";
    }
    u64 store_start = 0, store_address = 0, store_size = 0, store_count = 0, store_id = 0;
    double time_credit = 0, cpu_period;
    u64 transactions = 0, cpu_cycles = 0;
    std::string output;
    static constexpr u64 mailbox = 0x8f000000, magic = 0x4459434143484531ULL;
    struct RefillData { Job job; u64 descriptor, seq, destination; std::vector<uint8_t> bytes; };
    std::vector<RefillData> refills;
    std::map<u64, u64> sequences;
    u64 refills_completed = 0;
    json phases = json::array();
    json snapshot() {
        json j = {{"cpu_cycles", cpu_cycles}, {"dram_cycles", sys.device.cycle},
                  {"axi_transactions", transactions}, {"device", sys.device.summary()},
                  {"host", sys.host.summary()}, {"refill_bytes", sys.host_bytes}};
        j["max_read_outstanding"]=max_read_outstanding;
        j["max_write_outstanding"]=max_write_outstanding;
        j["unique_read_lines"]=phase_read_lines.size();
        j["unique_write_lines"]=phase_write_lines.size();
        for(const auto& [name,s]:axi_stats) {
            json histogram=json::object();
            for(auto [lat,n]:s.latencies) histogram[std::to_string(lat)]=n;
            j["axi_latency"][name]={{"requests",s.completed},{"sum_cycles",s.latency_sum},{"histogram_cycles",histogram}};
        }
        return j;
    }
    void command(u64 address) {
        if (address < mailbox || address >= mailbox + 4096) return;
        u64 d[8]; std::memcpy(d, data + address - mem_base, sizeof(d));
        if (d[0] != magic || sequences[address] >= d[1]) return;
        sequences[address] = d[1];
        if (address == mailbox + 3840) {
            if(d[3]) { phase_read_lines.clear(); phase_write_lines.clear(); in_phase=true; }
            auto j = snapshot(); j["step"] = d[2]; j["begin"] = bool(d[3]);
            phases.push_back(j);
            if(!d[3]) in_phase=false;
            sys.device.print();
            const auto path = output + "/device/dramsim3.json";
            if (std::filesystem::exists(path))
                std::filesystem::copy_file(path, output + "/phase_" + std::to_string(d[2]) +
                    (d[3] ? "_begin.json" : "_end.json"), std::filesystem::copy_options::overwrite_existing);
            return;
        }
        if (!d[4] || d[4] % 64 || d[3] % 64 || d[2] < mem_base || d[3] < mem_base ||
            d[2] - mem_base + d[4] > mem_size || d[3] - mem_base + d[4] > mem_size)
            throw std::runtime_error("Invalid RTL refill descriptor");
        std::vector<uint8_t> bytes(data + d[2] - mem_base, data + d[2] - mem_base + d[4]);
        auto job=sys.refill(d[3],d[4]);
        sys.host_trace[job->trace_index]["descriptor"]=address;
        refills.push_back({job,address,d[1],d[3],std::move(bytes)});
    }
    void complete_refills() {
        for (auto it = refills.begin(); it != refills.end();) {
            if (!it->job->done) { ++it; continue; }
            std::memcpy(data + it->destination - mem_base, it->bytes.data(), it->bytes.size());
            const u64 address = it->descriptor, seq = it->seq, trace_index=it->job->trace_index;
            sys.host_trace[trace_index]["data_visible"]=sys.device.cycle;
            sys.device.submit({{address, 64}}, true, "refill_ack", [this, address, seq, trace_index]() {
                sys.host_trace[trace_index]["ack"]=sys.device.cycle;
                std::memcpy(data + address - mem_base + 40, &seq, sizeof(seq));
                ++refills_completed;
            });
            it = refills.erase(it);
        }
    }
    static json config() {
        const char* path = std::getenv("DYCACHE_RTL_CONFIG");
        if (!path) throw std::runtime_error("Set DYCACHE_RTL_CONFIG");
        std::ifstream f(path); json c; f >> c; return c;
    }
public:
    mm_dycache_t(size_t base, size_t bytes, size_t word, size_t line,
                 backing_data_t& backing, size_t frequency)
      : mm_t(base, bytes, word, line, backing),
        sys(config(), std::getenv("DYCACHE_RTL_OUTPUT") ? std::getenv("DYCACHE_RTL_OUTPUT") : "rtl-results"),
        cpu_period(1e9 / frequency),
        output(std::getenv("DYCACHE_RTL_OUTPUT") ? std::getenv("DYCACHE_RTL_OUTPUT") : "rtl-results") {
        if (line != 64) throw std::runtime_error("RTL adapter requires 64-byte cache blocks");
        std::cerr << "DyCache AXI/DRAMsim3 initialized: CPU Hz=" << frequency << " base=" << base << " word=" << word << '\n';
        auto cfg=config();
        if(cfg.contains("payload_file")) {
            const u64 address=cfg.at("payload_base");
            std::ifstream f(cfg.at("payload_file").get<std::string>(),std::ios::binary|std::ios::ate);
            if(!f) throw std::runtime_error("Missing workload payload");
            const u64 bytes=f.tellg();
            if(address<mem_base || address-mem_base+bytes>mem_size) throw std::runtime_error("Payload out of mapped memory");
            f.seekg(0); f.read(reinterpret_cast<char*>(data+address-mem_base),bytes);
            if(!f) throw std::runtime_error("Incomplete workload payload");
        }
        for(const auto& r:cfg.value("regions",json::array()))
            regions.push_back({r.at("base"),r.at("bytes"),r.at("name")});
        instances().push_back(this);
        static bool registered = false;
        if (!registered) { std::atexit(print_all); registered = true; }
    }
    static std::vector<mm_dycache_t*>& instances() { static auto* v = new std::vector<mm_dycache_t*>; return *v; }
    static void print_all() {
        for (auto p : instances()) {
            p->sys.drain(); p->sys.device.print(); p->sys.host.print();
            json j = {{"axi_transactions", p->transactions}, {"device", p->sys.device.summary()},
                      {"host", p->sys.host.summary()}, {"refill_bytes", p->sys.host_bytes},
                      {"refills_completed", p->refills_completed}, {"host_trace",p->sys.host_trace}, {"dram_tck_ns",p->sys.device.tck}, {"cpu_frequency_hz",1e9/p->cpu_period}, {"phases", p->phases}, {"final_snapshot",p->snapshot()},
                      {"note", "16x16 BF16/FP32 RTL; timestamped modeled NVMe/host/PCIe transfers; payload checked by consumers"}};
            std::ofstream(p->output + "/rtl_memory.json") << j.dump(2) << '\n';
        }
    }
    bool ar_ready() override { return outstanding_reads < 16; }
    bool aw_ready() override { return !storing && outstanding_writes<16; }
    bool w_ready() override { return storing; }
    bool b_valid() override { return !writes.empty(); }
    u64 b_resp() override { return 0; }
    u64 b_id() override { return writes.empty() ? 0 : writes.front(); }
    bool r_valid() override { return !reads.empty(); }
    u64 r_resp() override { return 0; }
    u64 r_id() override { return reads.empty() ? 0 : reads.front().id; }
    void* r_data() override { return reads.empty() ? static_cast<void*>(data) : reads.front().data.data(); }
    bool r_last() override { return !reads.empty() && reads.front().last; }
    void tick(bool reset, bool ar_valid, u64 ar_addr, u64 ar_id, u64 ar_size, u64 ar_len,
              bool aw_valid, u64 aw_addr, u64 aw_id, u64 aw_size, u64 aw_len,
              bool w_valid, u64 w_strb, void* w_data, bool w_last, bool r_ready, bool b_ready) override {
        if (reset) return;
        // Sample all handshakes from the pre-edge ready/valid state.
        const bool accept_ar = ar_valid && ar_ready(), accept_aw = aw_valid && aw_ready();
        const bool accept_w = w_valid && w_ready();
        if (++cpu_cycles % 100000 == 0)
            std::cerr << "RTL progress cpu=" << cpu_cycles << " transactions=" << transactions
                      << " pending_reads=" << waiting.size() << "/" << outstanding_reads
                      << " responses=" << reads.size() << " writes=" << writes.size() << '\n';
        // Pop before creating callbacks so a newly generated response cannot be
        // consumed in the same tick in which valid first becomes visible.
        if (r_valid() && r_ready) { if (reads.front().last) --outstanding_reads; reads.pop(); }
        if (b_valid() && b_ready) { writes.pop(); --outstanding_writes; }
        if (accept_ar) {
            for(auto& h:sys.host_trace) if(h["descriptor"].get<u64>()==(ar_addr&~63ULL)) {
                if(!h.contains("poll_first")) h["poll_first"]=sys.device.cycle;
                h["poll_last"]=sys.device.cycle;
            }
            if (std::getenv("DYCACHE_AXI_DEBUG") && transactions < 100)
                std::cerr << "AXI R 0x" << std::hex << ar_addr << std::dec << " id=" << ar_id << '\n';
            if ((ar_addr & 63) + (ar_len + 1) * (1ULL << ar_size) > 64)
                throw std::runtime_error("AXI burst crosses a cache block");
            waiting.push_back(std::make_shared<Read>(Read{ar_addr, ar_id, ar_len + 1, 1ULL << ar_size,cpu_cycles}));
            ++outstanding_reads;
            max_read_outstanding=std::max(max_read_outstanding,outstanding_reads);
            if(in_phase) phase_read_lines.insert(ar_addr&~63ULL);
            ++transactions;
        }
        if (accept_aw) {
            ++outstanding_writes;
            max_write_outstanding=std::max(max_write_outstanding,outstanding_writes);
            current_write=std::make_shared<Write>(Write{aw_addr&~63ULL,aw_id});
            write_pending.push_back(current_write);
            if(in_phase) phase_write_lines.insert(aw_addr&~63ULL);
            store_start = store_address = aw_addr; store_size = 1ULL << aw_size;
            store_count = aw_len + 1; store_id = aw_id; storing = true; ++transactions;
            if ((aw_addr & 63) + store_count * store_size > 64)
                throw std::runtime_error("AXI write crosses a cache block");
        }
        if (accept_w) {
            write(store_address, static_cast<uint8_t*>(w_data), w_strb, store_size);
            store_address += store_size;
            if (--store_count == 0) {
                if (!w_last) throw std::runtime_error("Missing AXI WLAST");
                storing=false;
                auto w=current_write;
                sys.device.submit({{w->addr,64}},true,tag(w->addr,true),[this,w]() {
                    command(w->addr); w->done=true;
                });
            }
        }
        for (auto r : waiting) if (!r->submitted) {
            r->submitted = true;
            sys.device.submit({{r->addr & ~63ULL, 64}}, false, tag(r->addr,false), [this, r]() {
                auto& stats=axi_stats[tag(r->addr,false)];
                const u64 latency=cpu_cycles-r->accepted;
                ++stats.completed; stats.latency_sum+=latency; ++stats.latencies[latency];
                u64 start = r->addr / word_size * word_size;
                for (u64 i = 0; i < r->len; ++i)
                    r->responses.emplace_back(r->id, read(start + i * word_size), i + 1 == r->len);
                r->done = true;
            });
            break;
        }
        // Same-ID requests may overlap in DRAM, but AXI responses retain ID order.
        std::set<u64> blocked_ids;
        for (auto it = waiting.begin(); it != waiting.end();) {
            auto r = *it;
            if (!r->done || blocked_ids.count(r->id)) {
                blocked_ids.insert(r->id); ++it;
            } else {
                for (auto& response : r->responses) reads.push(std::move(response));
                it = waiting.erase(it);
            }
        }
        while(!write_pending.empty() && write_pending.front()->done) {
            writes.push(write_pending.front()->id); write_pending.pop_front();
        }
        time_credit += cpu_period;
        while (time_credit >= sys.device.tck) {
            sys.tick(); complete_refills(); time_credit -= sys.device.tck;
        }
    }
};
