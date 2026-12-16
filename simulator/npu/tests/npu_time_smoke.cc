/*
 * npu_time_smoke.cc - checks of the Device time contract (Device.h).
 *
 * A tiny device runs under StandaloneHost. Expected ticks are computed by
 * hand from the clock and memory latency, so a change in event ordering or
 * edge rounding shows up as a wrong tick.
 */
#include "npu/StandaloneHost.h"
#include "npu/gemmini/GemminiDevice.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace diollama::npu;

[[noreturn]] static void fail(int line, const char *expr)
{
    std::cerr << "FAIL line " << line << ": " << expr << "\n";
    std::exit(1);
}

#define CHECK(cond) \
    do { if (!(cond)) fail(__LINE__, #cond); } while (0)

/*
 * LoadDevice - the smallest model that uses every part of the contract.
 *
 * One command at a time:
 *   accept           -> issue a 64-byte read at the next clock edge
 *   memory response  -> finish two cycles after the next clock edge
 *   finish           -> respond with the first byte read, lift any Stall
 * A second command while one is in flight gets Stall.
 */
class LoadDevice final : public Device
{
public:
    LoadDevice(DeviceHost &host, Clock clock) : Device(host, clock, 4) {}

private:
    enum class State { Idle, IssueRead, WaitMemory, Finish };

    State    state_      = State::Idle;
    uint64_t command_id_ = 0;
    uint64_t value_      = 0;
    Tick     event_      = 0;   /* tick of IssueRead or Finish */

    Accept accept(const RawCommand &command) override
    {
        if (state_ != State::Idle)
            return Accept::Stall;

        command_id_ = command.command_id;
        state_      = State::IssueRead;
        event_      = edge_after_cycles(0);
        return Accept::Accepted;
    }

    std::optional<Tick> next_event() const override
    {
        if (state_ == State::IssueRead || state_ == State::Finish)
            return event_;
        return std::nullopt;            /* Idle, or waiting for memory */
    }

    void process_event() override
    {
        if (state_ == State::IssueRead) {
            if (!memory_port().try_submit({MemoryOp::Read, 0x1000, 64, {}}))
                throw std::logic_error("memory port full");
            state_ = State::WaitMemory;
            return;
        }

        state_ = State::Idle;           /* Finish */
        respond(command_id_, value_);
        unstall();
    }

    void memory_responded() override
    {
        const auto response = memory_port().poll_response();
        if (!response || response->status != MemoryStatus::Ok)
            throw std::logic_error("unexpected memory response");

        value_ = response->data.at(0);
        state_ = State::Finish;
        event_ = edge_after_cycles(2);
    }

    bool work_pending() const override { return state_ != State::Idle; }
};

static RawCommand make_command(uint64_t id)
{
    RawCommand c;
    c.command_id = id;
    return c;
}

/* Edges of a 1063-tick clock (940 MHz rounded down to whole picoseconds). */
static void clock_edges()
{
    const Clock clock{1063};
    CHECK(clock.edge_at_or_after(0)    == 0);
    CHECK(clock.edge_at_or_after(1)    == 1063);
    CHECK(clock.edge_at_or_after(1063) == 1063);
    CHECK(clock.edge_at_or_after(1064) == 2126);
}

/*
 * Timeline (period 1063, memory latency 5000):
 *
 *   t=100    idle device is brought to t=100; nothing runs
 *   t=1000   command 1 accepted; read issued at edge(1000)        = 1063
 *   t=1063   read leaves; device waits, nothing scheduled
 *   t=2000   command 2 -> Stall (command 1 in flight)
 *   t=6063   read returns (1063 + 5000); finish at edge(6063)+2*1063
 *                                         = 6378 + 2126           = 8504
 *   t=8504   response for command 1, then exactly one unstall
 *   t=8504   command 2 retried and accepted; read at edge(8504) = 8504
 *   t=13504  read returns; finish at edge(13504)+2126 = 13819+2126 = 15945
 */
static void contract()
{
    StandaloneHost host(0x2000, 5000);
    LoadDevice     device(host, Clock{1063});
    host.attach(device);
    host.write_bytes(0x1000, {0x5a});

    /* Rule 1/2: an idle device simply takes the host's time. */
    device.run_until(100);
    CHECK(device.now() == 100 && device.quiescent());

    host.issue(make_command(1), 1000);
    host.issue(make_command(2), 2000);

    /* A late command starts at the next edge after its own tick, not before. */
    host.run(1000);
    CHECK(device.next_event_tick() == Tick{1063});

    /* Rule 4: busy while waiting for memory, with nothing scheduled. */
    host.run(1063);
    CHECK(!device.next_event_tick() && !device.quiescent());

    /* Rule 5: command 2 stalls at 2000 and is retried once, at the unstall. */
    host.run();
    CHECK(host.accepts.size() == 2 && host.accepts[0] == 1000 && host.accepts[1] == 8504);
    CHECK(host.unstalls.size() == 1 && host.unstalls[0] == 8504);

    CHECK(host.responses.size() == 2);
    CHECK(host.responses[0].when == 8504  && host.responses[0].command_id == 1);
    CHECK(host.responses[1].when == 15945 && host.responses[1].command_id == 2);
    CHECK(host.responses[0].value == 0x5a);   /* real bytes from memory */
    CHECK(host.faults.empty() && device.quiescent());

    /* Rule 1: going back in time is a host bug and is refused. */
    bool refused = false;
    try {
        device.run_until(100);
    } catch (const std::logic_error &) {
        refused = true;
    }
    CHECK(refused);
}

static void fp_mesh_hop_latency()
{
    using namespace diollama::npu::gemmini;
    GemminiTiming t;
    t.mesh_hop_cycles = 3;
    t.mesh_output_delay = 0;
    for (const uint32_t dim : {16u, 4u}) {
        CHECK(t.mesh_extra_cycles(dim, true) == (dim == 16 ? 61 : 13));
        CHECK(t.mesh_extra_cycles(dim, false) == 0);
    }
}

int main()
{
    clock_edges();
    contract();
    fp_mesh_hop_latency();
    std::cout << "NPU_TIME_PASS\n";
    return 0;
}
