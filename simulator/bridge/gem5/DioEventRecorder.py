# Copyright (c) 2026 Ajou University AISA Lab
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are
# met: redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer;
# redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution;
# neither the name of the copyright holders nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

from m5.params import NULL, Param, VectorParam
from m5.proxy import Parent
from m5.SimObject import PyBindMethod, SimObject


class DioEventRecorder(SimObject):
    type = "DioEventRecorder"
    cxx_header = "bridge/gem5/dio_event_recorder.hh"
    cxx_class = "gem5::DioEventRecorder"
    cxx_exports = [
        PyBindMethod("stopActivity"), PyBindMethod("startActivity"), PyBindMethod("busyHarts"),
        # Counter protocol rows at CPU handoffs (docs/diollama-sdk.md section 5).
        PyBindMethod("deferHandoffClose"), PyBindMethod("markHandoff"), PyBindMethod("markClose"),
        PyBindMethod("setDetailed"), PyBindMethod("snapshotCountersNow"), PyBindMethod("markEpoch"),
        PyBindMethod("markCpuEpoch"), PyBindMethod("rememberCpus"), PyBindMethod("snapshotRememberedCpus"),
        PyBindMethod("readStat"),
    ]

    system = Param.System(Parent.any, "System whose harts emit events")
    file = Param.String("diollama-events.tsv", "DioLlama event file in simout")
    wired_hart = Param.Unsigned(0, "Hart attributed the Gemmini commands")
    npu = Param.NpuBridge(NULL, "NPU whose trace marks the commands unfinished at roi_end")
    sdk_version = Param.Unsigned(0, "SDK version declared in the program ELF")
    switch_step = Param.Int(-1, "CPU switch step (-1 disables the trigger)")
    switch_layer = Param.Int(-1, "CPU switch layer (-2 for the step marker)")
    exit_step = Param.Int(-1, "Exit step (-1 disables the trigger)")
    exit_layer = Param.Int(-1, "Exit layer (-2 for the step marker)")
    unit_depth = Param.Unsigned(0, "Coordinator span depth of a unit in the switch layer (0: switch the whole layer)")
    detailed_units = VectorParam.Unsigned([], "Ordinals of the units of the switch layer run on the switch CPU")
    initial_step = Param.Int(-1, "Step at restore before the first step marker")
    record_states = Param.Bool(True, "Record exact per-hart ROI state transitions")
    sample_period = Param.Latency("0ns", "Time between CPU activity samples (0 disables)")
    record_counters = Param.Bool(True, "Record counter snapshots and control rows")
    record_counter_groups = Param.Bool(True, "Record snapshot manifests and their independent index")
    counter_stats = VectorParam.String([], "stats snapshotted (paths relative to system)")
    counter_names = VectorParam.String([], "row names (dio.counter.<name>), same length")
    initial_detailed = Param.Bool(True, "The wired hart starts on a timed CPU (dio.counter.detailed)")
    dump_units = Param.Bool(False, "QA only: exit with cause dio_dump after each handoff's post-switch rows")
    dump_step = Param.Int(-1, "QA only: exit with cause dio_dump at the markers of this step (-1 disables)")
    dump_roi_end = Param.Bool(False, "QA only: exit with cause dio_dump after the ROI end rows")
