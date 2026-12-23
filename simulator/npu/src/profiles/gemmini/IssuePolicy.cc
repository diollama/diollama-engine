#include "npu/profiles/gemmini/IssuePolicy.h"
#include "npu/profiles/gemmini/ExecuteController.h"

#include <algorithm>
#include <iterator>

namespace diollama::npu::gemmini
{

/*
 * Must @newer wait for @older (older in program order, not completed)?
 * Same queue: no; issue order alone serializes it. Across queues the RTL
 * hazards (RAW / WAR / WAW on local rows):
 *
 *   newer LD  vs EX: dst overlaps EX opa or opb    vs ST: dst overlaps ST src
 *   newer EX  vs LD: opa or opb overlaps LD dst    vs ST: EX dst overlaps ST src
 *   newer ST  vs LD: src overlaps LD dst           vs EX: src overlaps EX dst
 */
bool IssuePolicy::conflicts(const Entry &newer, const Entry &older) const
{
    if (serial_)
        return true;
    // Memory commands have no implicit EX ordering. A destination can
    // conflict with either source or the destination, in either direction.
    if (newer.queue == Queue::Memory || older.queue == Queue::Memory) {
        auto writes = [](const Entry &a, const Entry &b) {
            return a.opa_is_dst && (a.opa.overlaps(b.opa) || a.opa.overlaps(b.opb) ||
                                    a.opa.overlaps(b.opc));
        };
        return writes(newer, older) || writes(older, newer);
    }
    if (newer.queue == older.queue)
        return false;

    switch (newer.queue) {
    case Queue::Memory: break; // handled above
    case Queue::Load:
        return older.queue == Queue::Execute
                   ? newer.opa.overlaps(older.opa) || newer.opa.overlaps(older.opb)
                   : newer.opa.overlaps(older.opa);
    case Queue::Execute:
        return older.queue == Queue::Load
                   ? newer.opa.overlaps(older.opa) || newer.opb.overlaps(older.opa)
                   : newer.opa_is_dst && newer.opa.overlaps(older.opa);
    case Queue::Store:
        return older.queue == Queue::Load
                   ? newer.opa.overlaps(older.opa)
                   : older.opa_is_dst && newer.opa.overlaps(older.opa);
    }
    return false;
}

/*
 * An LD/ST controller issues one command at a time: a command still
 * starting, running its CONFIG, or with DMA requests left to send blocks
 * the next one (only waiting for responses may overlap, up to nCmds).
 */
static bool issuing(const std::vector<Slot> &units, Queue queue)
{
    return std::any_of(units.begin(), units.end(), [&](const Slot &u) {
        return u.busy && u.queue == queue &&
               (u.phase == Phase::Start ||
                (u.phase == Phase::Finish && command_spec(u.q.funct).kind == CommandKind::Config) ||
                 (u.phase == Phase::Memory && u.cur.row_state != RowState::Done));
    });
}

/*
 * Give free slots the oldest unissued commands of their queue, in order,
 * while each is free of hazards. Same-queue dependence clears on issue,
 * not completion (ReservationStation.scala:312,319,334,417-431).
 */
void IssuePolicy::try_issue(Station &rs, std::vector<Slot> &units, Tick edge,
                            const Tick (&port_free)[4], bool draining_store,
                            const ExecuteController &execute) const
{
    if (serial_ && draining_store)
        return;
    for (Queue queue : {Queue::Load, Queue::Execute, Queue::Store, Queue::Memory}) {
        if (queue == Queue::Memory && !memory_)
            break;
        for (auto it = rs.oldest_unissued(queue, rs.begin()); it != rs.end();
             it = rs.oldest_unissued(queue, std::next(it))) {
            if ((queue == Queue::Load || queue == Queue::Store) && issuing(units, queue))
                break;
            const auto kind = command_spec(it->q.funct).kind;
            if (queue == Queue::Execute &&
                std::count_if(units.begin(), units.end(), [&](const Slot &u) {
                    return u.busy && u.queue == queue &&
                           (command_spec(u.q.funct).kind == CommandKind::Preload) ==
                           (kind == CommandKind::Preload);
                }) >= ex_in_flight_)
                break;
            auto slot = units.end();
            for (auto u = units.begin(); u != units.end(); ++u)
                if (u->queue == queue && !u->busy && (slot == units.end() || u->event < slot->event))
                    slot = u;
            if (slot == units.end())
                break;

            const bool blocked = std::any_of(rs.begin(), it, [&](const Entry &o) {
                /* CONFIG changes the writeback controls too; it may not
                 * overtake an older mesh result (ExecuteController:541). */
                if (queue == Queue::Execute && o.queue == queue &&
                    (command_spec(o.q.funct).kind == CommandKind::Config ||
                     (kind == CommandKind::Config && !execute.awaiting_compute(o.seq))))
                    return true;
                return conflicts(*it, o);
            });
            if (blocked)
                break;                     /* only the oldest may issue */

            it->issued  = true;
            slot->busy  = true;
            slot->seq   = it->seq;
            slot->q     = it->q;
            slot->phase = Phase::Start;
            slot->event = std::max({slot->event, edge, port_free[int(queue)], it->earliest});
        }
    }
}

} /* namespace diollama::npu::gemmini */
