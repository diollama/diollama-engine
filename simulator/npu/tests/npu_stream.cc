#include "StreamReference.h"

#include <cstdlib>
#include <iostream>
#include <string_view>

using namespace diollama::npu::runtime;

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "FAIL line " << __LINE__ << ": " #expr "\n"; \
    std::exit(1); \
} } while (0)

static const Transaction first{{-7, 9}, {true, false}, 42, true, 1, 30, 55, false};
static const Transaction masked{{0, 0}, {false, false}, 43, false, 2, 31, 56, true};

static void comb_has_no_storage()
{
    Channel wire(ChannelKind::Comb);
    auto blocked = wire.step(first, false);
    CHECK(!blocked.accepted && !blocked.output);
    CHECK(!wire.step(std::nullopt, true).output);
    auto pass = wire.step(masked, true);
    CHECK(pass.accepted && pass.output && pass.output->completion_tag == 56);
}

static void full_pipeline_needs_drain()
{
    Channel fifo(ChannelKind::Pipeline, 1);
    auto fill = fifo.step(first, true);
    CHECK(fill.accepted && !fill.output);
    auto blocked = fifo.step(masked, false);
    CHECK(!blocked.accepted && !blocked.output);
    auto replace = fifo.step(masked, true);
    CHECK(replace.accepted && replace.output && replace.output->sequence == 1);
    CHECK(fifo.step(std::nullopt, true).output.value().sequence == 2);
    CHECK(!fifo.step(std::nullopt, true).output);
}

static void depth_is_not_latency()
{
    Channel fifo(ChannelKind::Pipeline, 2);
    CHECK(!fifo.step(first, true).output);
    CHECK(fifo.step(masked, true).output.value().sequence == 1);
    CHECK(fifo.step(first, false).accepted);
    CHECK(!fifo.step(first, false).accepted);
    CHECK(fifo.step(std::nullopt, true).output.value().sequence == 2);
    CHECK(fifo.step(std::nullopt, true).output.value().sequence == 1);
}

static void mesh_preserves_rows()
{
    StreamReference mesh(EdgeMode::NonStallable);
    bool refused = false;
    try {
        mesh.unit({1, 2, {}});
    } catch (const std::invalid_argument &e) {
        refused = std::string_view(e.what()) == "NonStallable requires II=1";
    }
    CHECK(refused);
    mesh.unit({2, 1, {}});
    mesh.channel(ChannelKind::Comb);
    mesh.unit({1, 1, {}});
    for (const auto &row : {first, masked}) {
        auto push = mesh.step(row, true);
        CHECK(push.accepted && !push.output);
    }
    CHECK(!mesh.step(std::nullopt, true).output);
    for (const auto &row : {first, masked}) {
        auto out = mesh.step(std::nullopt, true).output.value();
        CHECK(out.payload == row.payload && out.lane_mask == row.lane_mask);
        CHECK(out.destination == row.destination && out.accumulate == row.accumulate);
        CHECK(out.sequence == row.sequence && out.parent_id == row.parent_id);
        CHECK(out.completion_tag == row.completion_tag && out.last == row.last);
    }
}

static void downstream_ii_and_backpressure()
{
    StreamReference path(EdgeMode::ReadyValid);
    path.channel(ChannelKind::Pipeline, 1);
    path.unit({1, 2, {}});
    CHECK(path.step(first, true).accepted);        // 0: FIFO fills
    CHECK(path.step(masked, true).accepted);       // 1: unit takes first
    auto busy = path.step(first, true);            // 2: II holds masked in FIFO
    CHECK(!busy.accepted && busy.output.value().sequence == 1);
    CHECK(path.step(first, false).accepted);       // 3: unit takes masked
    CHECK(!path.step(masked, false).accepted);     // 4
    auto held = path.step(masked, false);          // 5: II elapsed but sink blocked
    CHECK(!held.accepted && !held.output);
    auto resume = path.step(masked, true);         // 6: both registers advance
    CHECK(resume.accepted && resume.output.value().completion_tag == 56);
    CHECK(path.step(std::nullopt, true).output.value().sequence == 1);
    CHECK(!path.step(std::nullopt, true).output);
    CHECK(path.step(std::nullopt, true).output.value().sequence == 2);
}

static void future_bank_conflict()
{
    const Resource bank{1, 0, PortClass::Shared};
    StreamReference path(EdgeMode::ReadyValid);
    path.unit({1, 1, {{0, bank, Access::Read, 1}, {1, bank, Access::Write, 2}}});
    CHECK(path.step(first, true).accepted);
    auto conflict = path.step(masked, true);
    CHECK(!conflict.accepted && conflict.output.value().sequence == 1);
    CHECK(path.step(masked, true).accepted);
    CHECK(path.step(std::nullopt, true).output.value().sequence == 2);
}

int main()
{
    comb_has_no_storage();
    full_pipeline_needs_drain();
    depth_is_not_latency();
    mesh_preserves_rows();
    downstream_ii_and_backpressure();
    future_bank_conflict();
    std::cout << "NPU_STREAM_PASS\n";
}
