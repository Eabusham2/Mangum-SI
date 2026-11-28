"""Test-only bounded CPU KV eviction at real token notification boundaries."""
import worker as stock


class ColdFixtureWorker(stock.Worker):
    def notify(self, event_type, brain_id="", job_id="", stream_id="", sequence=None,
               action_id="", progress=None, message="", data=None):
        if event_type == "chat-token" and stream_id == "fixture-primary-kv-resume" and brain_id == "mini-solo-live-desktop":
            brain = self.brains.get(brain_id)
            pager = getattr(brain, "working_attention_pager", None)
            if pager is not None and pager.retained_kv_spill_only:
                with pager._state_lock:
                    # Simulate pressure without touching RAM authority, cache
                    # geometry, learning, sampler state, or checkpoint code.
                    pager._evict_to(0, _allow_protected=True)
                    observed = pager.status()
                super().notify("mini-fixture-cold-kv", brain_id=brain_id, stream_id=stream_id, data={
                    "spillBytes": observed["spillBytes"], "bytesRead": observed["bytesRead"],
                    "bytesWritten": observed["bytesWritten"]})
        return super().notify(event_type, brain_id, job_id, stream_id, sequence, action_id, progress, message, data)


if __name__ == "__main__":
    stock.Worker = ColdFixtureWorker
    raise SystemExit(stock.main())
