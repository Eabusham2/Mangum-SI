"""Observe the real Mini ABI on the ordinary Desktop chat path (test only)."""
from dataclasses import replace
import os
from pathlib import Path
from time import perf_counter_ns

import worker as stock
from omni_core import mini_linear_acceleration as speed, mini_littlebit_batch as batches
from omni_core.mini_native_kernel import load_mini_native_kernel


def observe_installed_kernel():
    directory = Path(os.environ["OMNI_MINI_CPU_FIXTURE_KERNEL_ROOT"])
    original = load_mini_native_kernel(directory)
    if original is None:
        raise RuntimeError("The disposable test did not stage its Mini CPU ABI.")
    counters = {"probeCalls": 0, "generationCalls": 0, "refusedCalls": 0,
                "signatureCalls": 0, "signatureNs": 0}
    preparations = []
    warm = os.environ.get("OMNI_MINI_CPU_FIXTURE_WARM") == "1"
    probing = False
    selected = speed.prepare_mini_cpu_acceleration
    original_signature = speed._decoder_signature

    def measured_signature(decoder):
        start = perf_counter_ns()
        try:
            return original_signature(decoder)
        finally:
            counters["signatureCalls"] += 1
            counters["signatureNs"] += perf_counter_ns() - start

    def forward(*args):
        status = original.forward(*args)
        counters["probeCalls" if probing else "generationCalls"] += 1
        counters["refusedCalls"] += status != 0
        return status

    kernel = replace(original, forward=forward)

    def prepare(decoder):
        nonlocal probing
        probing = True
        try:
            report = selected(decoder)
            return report
        finally:
            probing = False

    batches.installed_mini_cpu_kernel = lambda: kernel
    if not warm:
        speed._decoder_signature = measured_signature
    speed.prepare_mini_cpu_acceleration = prepare
    native_prepare = stock.AdaptiveBrain.prepare_native_execution

    def observed_prepare(brain, **kwargs):
        before = dict(counters)
        start = perf_counter_ns()
        report = native_prepare(brain, **kwargs)
        if kwargs.get("operation") == "chat":
            preparations.append({"migrationDeferred": report.get("migrationDeferred"),
                "elapsedMs": (perf_counter_ns() - start) / 1e6,
                "activityPages": brain.working_attention_pager.status()["livePages"],
                "format": brain.config.native_architecture.get("formatVersion"),
                "report": report.get("miniAcceleration"),
                "probeCalls": counters["probeCalls"] - before["probeCalls"],
                "refusedCalls": counters["refusedCalls"] - before["refusedCalls"],
                "signatureCalls": counters["signatureCalls"] - before["signatureCalls"],
                "signatureMs": (counters["signatureNs"] - before["signatureNs"]) / 1e6})
        return report

    stock.AdaptiveBrain.prepare_native_execution = observed_prepare

    class ObservedWorker(stock.Worker):
        def chat(self, params, request_id):
            before = dict(counters)
            result = super().chat(params, request_id)
            stream_id = params.get("streamId")
            if stream_id == "mini-cpu-observed-turn" or warm and stream_id in {
                    "mini-cpu-warm-prime", "mini-cpu-warm-first", "mini-cpu-warm-second"}:
                prepared = preparations[-1] if preparations else {}
                self.notify("mini-fixture-cpu-abi", brain_id=params["brainId"], stream_id=params["streamId"], data={
                    "kernelSha256": original.identity[3],
                    "reports": [prepared["report"]] if prepared.get("report") is not None else [],
                    "preparation": prepared,
                    "probeCalls": prepared.get("probeCalls", 0),
                    "generationCalls": counters["generationCalls"] - before["generationCalls"],
                    "refusedCalls": counters["refusedCalls"] - before["refusedCalls"] + prepared.get("refusedCalls", 0),
                    "generationSignatureCalls": counters["signatureCalls"] - before["signatureCalls"],
                    "generationSignatureMs": (counters["signatureNs"] - before["signatureNs"]) / 1e6,
                })
            return result

    return ObservedWorker


if __name__ == "__main__":
    stock.Worker = observe_installed_kernel()
    raise SystemExit(stock.main())
