"""NEW genuine CfC numeric/MSS COMPONENT controls, not a whole Brain proof.

No implicit build or runtime permission. The approved runner supplies an
existing explicit temporary ABI3 directory; this draft imports production
only after its test-only review opt-in. Actual policy/OS, 8MiB physical pool,
private CPU RNG, canonical owners, Step journal and MSS are exercised. Dense
weights below are tiny TEST REFERENCES, never engine learned mirrors.
"""
from contextlib import ExitStack
import ctypes
import gc
import importlib
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("OMNI_BASIC_CFC_COMPONENT_REVIEWED")=="1","CfC component draft awaits joined source review")
class BasicCfCComponentCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for key,name in {"torch":"torch","B":"omni_core.brain","M":"omni_core.model","O":"omni_core.offload",
                "F":"omni_core.basic_native_factory","C":"omni_core.basic_native_state","V":"omni_core.basic_liquid",
                "L":"omni_core.liquid","D":"omni_core.basic_liquid_layout","A":"omni_core.basic_autograd",
                "P":"omni_core.basic_ternary_codec","S":"omni_core.basic_learning","N":"omni_core.basic_training_namespace",
                "NP":"omni_core.native_core_paging","W":"omni_core.working_attention_paging",
                "R":"omni_core.shared_resource_ledger","TR":"omni_core.training_randomness"}.items():
            setattr(cls,key,importlib.import_module(name))
        supplied=os.environ.get("OMNI_BASIC_CFC_COMPONENT_KERNEL_DIRECTORY")
        if not supplied:raise RuntimeError("CfC controls need a separately approved temporary ABI3; never auto-build")
        cls.native=Path(supplied).resolve()
        from omni_core.basic_native_kernel import basic_library_name
        for name in(basic_library_name(),"basic-manifest.json"):
            if (cls.native/name).is_symlink()or not(cls.native/name).is_file():
                raise RuntimeError("CfC fixture lacks its actual approved ABI3 dependency: "+name)

    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.directory=Path(tempfile.mkdtemp(prefix="omni-basic-cfc-",dir=os.environ.get("OMNI_BASIC_CFC_COMPONENT_SCRATCH_ROOT")))
        self.domains,self.pagers,self.activities,self.namespaces=[],[],[],[];self.ledger=None
        self.addCleanup(self.retire)
        for kind in(self.B.AdaptiveBrain,self.M.OmniDecoder):
            self.stack.enter_context(patch.object(kind,"__init__",side_effect=AssertionError("full neural constructor forbidden")))
        self.stack.enter_context(patch.object(self.O.ResourcePolicy,"_adaptive_disk_reserve",staticmethod(lambda _total:self.O.GIB)))
        self.ledger=self.R.SharedResourceLedger(self.directory/"quota.sqlite3")
        self.policy=self.O.ResourcePolicy(self.directory,ram_reserve_bytes=self.O.MIB,disk_reserve_bytes=self.O.GIB,
            shared_resource_owner_id="basic-cfc-component",shared_storage_pool_bytes=8*self.O.MIB,
            shared_ledger=self.ledger,execution_device="cpu")
        self.assertIsNone(self.policy.reading_provider)
        if shutil.disk_usage(self.directory).free<self.O.GIB+8*self.O.MIB:self.skipTest("actual statfs refused1GiB floor/8MiB pool")
        if self.policy.status(estimated_ram_bytes=8*self.O.MIB,fresh_memory_sample=True)["memoryPressure"]:
            self.skipTest("actual OS policy refused headroom; no fabricated readings")

    def retire(self):
        outcome=self._outcome;result=None if outcome is None else outcome.result
        own=lambda value:value is self or getattr(value,"test_case",None)is self
        failed=(any(own(t)and error is not None for t,error in getattr(outcome,"errors",()))or
            result is not None and any(own(t)for t,_error in result.failures+result.errors))
        skipped=(any(own(t)for t,_why in getattr(outcome,"skipped",()))or
            result is not None and any(own(t)for t,_why in result.skipped))
        cleanup=None
        try:
            gc.collect()
            for ns in reversed(self.namespaces):ns.close()
            for domain in reversed(self.domains):
                if domain._learning_step is not None:domain._learning_step.retry_cleanup()
                domain.close()
            for working in reversed(self.activities):working.close()
            for pager in reversed(self.pagers):pager.close()
            if self.ledger is not None:
                with self.ledger._transaction()as db:
                    self.assertEqual(db.execute("SELECT COALESCE(SUM(bytes),0) FROM leases WHERE kind='ram' AND state='pending'").fetchone()[0],0)
        except BaseException as error:cleanup=error
        physical,seen=0,set()
        for path in self.directory.rglob("*"):
            try:value=path.lstat()
            except FileNotFoundError:continue
            if(value.st_dev,value.st_ino)not in seen:
                seen.add((value.st_dev,value.st_ino));physical+=value.st_blocks*512 if hasattr(value,"st_blocks")else value.st_size
        if physical>8*self.O.MIB and cleanup is None:cleanup=AssertionError("actual CfC physical scratch exceeded8MiB")
        retained=failed or cleanup is not None
        print("BASIC_CFC_COMPONENT_SCRATCH "+json.dumps({"test":self.id(),"path":str(self.directory),"physicalBytes":physical,
            "retained":retained,"cleanupAcknowledged":cleanup is None,"verified":not failed and not skipped and cleanup is None,
            "numericComponentLearning":True,"wholeBrain":False}),flush=True)
        if not retained:shutil.rmtree(self.directory)
        if cleanup is not None:raise cleanup

    def pager(self,name):
        value=self.NP.NativeCorePager(self.directory/name,resource_policy=self.policy,cpu_hot_bytes=self.O.MIB,chunk_bytes=65536)
        self.pagers.append(value);return value
    def working(self,domain,name):
        value=self.W.WorkingAttentionPager(self.directory/name,resource_policy=self.policy,compute_device="cpu",
            resident_budget_bytes=self.O.MIB,scratch_budget_bytes=65536,device_tile_budget_bytes=65536,page_tokens=8)
        self.activities.append(value);domain.bind_working_pager(value)
    def born(self,name="born"):
        declaration=self.D.BasicCfCDeclaration("liquid.cell",73,6)
        with patch.object(self.L.CfCCell,"__init__",side_effect=AssertionError("ordinary CfC initializer forbidden")):
            domain=self.F.BasicNativeDomain.native_cfc_component(self.policy,self.pager(name),(declaration,),seed=73061,kernel_directory=self.native)
        self.domains.append(domain);self.working(domain,name+"-activity")
        return domain,domain._nodes[declaration.module_name]
    def activity(self,cell,*,grad=False):
        x=(self.torch.arange(2*cell.input_size*2,dtype=self.torch.float32).view(2,cell.input_size*2)[:,::2]/97.-1).detach()
        state=(self.torch.arange(2*cell.hidden_size*2,dtype=self.torch.float32).view(2,cell.hidden_size*2)[:,::2]/19.-.2).detach()
        # Preserve genuine strided views after numeric initialization.
        x=self.torch.stack((x,x),dim=-1)[...,0].detach().requires_grad_(grad)
        state=self.torch.stack((state,state),dim=-1)[...,0].detach().requires_grad_(grad)
        return x,state
    def stream(self,owner,bias=False):
        prefix="_basic_bias_"if bias else"_basic_"
        codes=getattr(owner,prefix+"codes");scales=getattr(owner,prefix+"scales_le")
        raw=b"".join(owner._read_bytes(codes,i,min(65536,codes.numel()-i))for i in range(0,codes.numel(),65536))
        pairs=b"".join(owner._read_bytes(scales,i,min(65536,scales.numel()-i))for i in range(0,scales.numel(),65536))
        spec=owner.layout.bias_stream if bias else owner.layout.weights
        return self.torch.tensor([level*struct.unpack_from("<e",pairs,i//128*2)[0]
            for i,level in enumerate(self.P.iter_unpack_trits(spec,raw))],dtype=self.torch.float64)
    def reference(self,cell,x,state,elapsed,*,grad=False):
        original=self.V.require_basic_cfc(cell);joined=self.torch.cat((x,state),-1);parameters=[];values=[]
        for owner in original[1]:
            weight=self.stream(owner).view(owner.layout.rows,owner.layout.columns).requires_grad_(grad)
            bias=self.stream(owner,True).requires_grad_(grad);parameters.append((weight,bias))
            values.append((joined.double().matmul(weight.t())+bias).float())
        candidate=self.torch.tanh(values[0]);gate=self.torch.sigmoid(values[1]);tau=self.torch.nn.functional.softplus(values[2])+.1
        return state+(1-self.torch.exp(-self.torch.tensor(elapsed,dtype=self.torch.float32)/tau))*gate*(candidate-state),parameters
    def train_cell(self,domain,cell):
        original_states={name:owner._canonical_state for name,owner in domain.owners};rng=domain._rng_state()
        x,state=self.activity(cell,grad=True);rx=x.detach().requires_grad_();rs=state.detach().requires_grad_()
        reference,parameters=self.reference(cell,rx,rs,.75,grad=True)
        dy=self.torch.arange(reference.numel(),dtype=self.torch.float32).reshape(reference.shape)/31.-.1
        with self.S.basic_packed_online_step((domain.root,),learning_rate=.0625)as step:
            actual=cell(x,state,.75)
            self.assertTrue(self.torch.allclose(actual,reference,atol=2e-6,rtol=2e-6))
            loss=(actual*dy).sum();loss.backward();(reference*dy).sum().backward()
            self.assertTrue(self.torch.allclose(x.grad,rx.grad,atol=3e-6,rtol=3e-5))
            self.assertTrue(self.torch.allclose(state.grad,rs.grad,atol=3e-6,rtol=3e-5))
            self.assertEqual(len(step._bindings),4);self.assertTrue(all(binding.backward_complete for binding in step._bindings))
            self.assertIsNone(step.snapshot.outer_owner);self.assertIs(self.F.require_basic_component(domain),domain)
            self.assertTrue(self.torch.equal(rng,domain._rng_state()))
            expected={}
            for owner,(weight,bias)in zip(self.V.require_basic_cfc(cell)[1],parameters):
                expected[owner.owner_id,"weights"]=weight.grad.float().flatten();expected[owner.owner_id,"bias"]=bias.grad.float()
                self.assertIs(owner._canonical_state,original_states[owner.owner_id])
            found={key:self.torch.zeros_like(value)for key,value in expected.items()}
            for owner,stream,group,gradient in step.controller.basic_groups.gradients():
                spec=owner.layout.weights if stream=="weights"else owner.layout.bias_stream
                from omni_core.basic_ternary_layout import group_bit_span
                span=group_bit_span(spec,group);found[owner.owner_id,stream][span.logical_start:span.logical_start+span.trits]=gradient
            for key in expected:self.assertTrue(self.torch.allclose(found[key],expected[key],atol=3e-6,rtol=3e-5),str(key))
            actual=loss=reference=parameters=x=state=rx=rs=dy=None;gc.collect()
        self.assertIsNone(domain._batch_snapshot);self.assertIsNone(domain._learning_step)
        for _name,owner in domain.owners:owner.retry_cleanup()
    def save(self,domain):
        store=self.O.MutableStateStore(self.directory/"state",domain.source_id,self.policy)
        replay=self.O.DurableReplayBuffer(self.directory/"replay.sqlite3",self.policy)
        with domain.checkpoint_source()as source:
            pointer=source.stage(store,replay);source.publish(store,pointer)
        return store,replay,pointer

    def test_actual_cfc_constructor_plain_three_owners_zero_bias_rng_and_reference(self):
        global_before=self.torch.get_rng_state().clone();domain,cell=self.born()
        self.assertIs(type(cell),self.V.BasicCfCCell);self.assertEqual(len(domain.owners),3)
        self.assertEqual(domain._drawn_trits,3*6*79)
        self.assertEqual(list(domain.root.parameters()),[])
        self.assertTrue(all(value.dtype==self.torch.uint8 for value in domain.root.buffers()))
        for _name,owner in domain.owners:
            self.assertFalse(hasattr(owner,"_connection_state"));self.assertEqual(self.stream(owner,True).tolist(),[0.]*6)
        x,state=self.activity(cell)
        with self.torch.no_grad():
            actual=cell(x,state,.75);reference,_parameters=self.reference(cell,x,state,.75)
            self.assertTrue(self.torch.allclose(actual,reference,atol=2e-6,rtol=2e-6))
            zero=cell(x,state,0.);self.assertTrue(self.torch.equal(zero,state))
        self.assertTrue(self.torch.equal(global_before,self.torch.get_rng_state()))
        with self.assertRaises(RuntimeError):domain.require_brain_coverage()
        with self.assertRaises(RuntimeError):cell.train(True)
        with self.torch.no_grad(),self.assertRaises(ValueError):cell(x,state,True)
        actual=zero=reference=_parameters=x=state=None

    def test_actual_input_state_adjoints_precede_all_three_flat128_journal_updates(self):
        domain,cell=self.born();global_before=self.torch.get_rng_state().clone()
        before={name:(owner.mutation_epoch,owner._digests())for name,owner in domain.owners};rng=domain._rng_state()
        self.train_cell(domain,cell)
        self.assertEqual(domain._learning_head[0],1)
        for name,owner in domain.owners:
            epoch,raw=before[name]
            self.assertEqual(owner.mutation_epoch,epoch+int(owner._digests()!=raw))
        self.assertTrue(self.torch.equal(domain._rng_state(),domain._expected_rng))
        self.assertFalse(self.torch.equal(rng,domain._rng_state()))
        self.assertTrue(self.torch.equal(global_before,self.torch.get_rng_state()))

    def test_existing_mss_v6_activity_fresh_defer_and_same_private_rng_continuation(self):
        domain,cell=self.born();self.train_cell(domain,cell);x,state=self.activity(cell)
        with self.torch.no_grad():output=cell(x,state,.5)
        saved=domain.adopt_cfc_activity(cell,output);self.assertEqual(saved.data_ptr(),output.data_ptr())
        store,replay,pointer=self.save(domain)
        record=store._generation(pointer)["metadata"]["basicComponent"]
        self.assertEqual(record["version"],6);self.assertEqual(record["activity"][0]["shape"],[2,6])
        for key,replacement in(("hiddenSize",True),("inputSize",73.0)):
            bad=json.loads(json.dumps(record));bad["cfcViews"][0][key]=replacement
            with self.assertRaises(ValueError):self.C._parse_record(bad)
        restored=self.C.restore_basic_component(store,pointer,self.pager("restored"),replay,self.directory/"restored-engine",kernel_directory=self.native)
        self.domains.append(restored);self.working(restored,"restored-activity");other=restored._nodes["liquid.cell"]
        restored_state=restored.cfc_activity(other);self.assertTrue(self.torch.equal(restored_state,saved))
        self.assertNotEqual(restored_state.data_ptr(),saved.data_ptr())
        self.assertTrue(self.torch.equal(domain._rng_state(),restored._rng_state()))
        for (_name,left),(_same,right)in zip(domain.owners,restored.owners):
            self.assertIsNot(left,right);self.assertEqual(left._digests(),right._digests());self.assertEqual(left.mutation_epoch,right.mutation_epoch)
        with self.torch.no_grad():
            actual=cell(x,saved,.25);expected=other(x,restored_state,.25)
            self.assertTrue(self.torch.equal(actual,expected))
        actual=expected=output=saved=restored_state=x=state=None;domain.discard_cfc_activity();restored.discard_cfc_activity();gc.collect()
        self.train_cell(domain,cell);self.train_cell(restored,other)
        self.assertTrue(self.torch.equal(domain._rng_state(),restored._rng_state()))
        self.assertEqual([owner._digests()for _name,owner in domain.owners],[owner._digests()for _name,owner in restored.owners])

    def test_activity_quota_precedes_copies_callback_reentry_and_original_state_tamper_refuse(self):
        domain,cell=self.born();x,state=self.activity(cell);reserve=self.policy.reserve_ram;seen=[]
        def inspect(amount,purpose="native RAM allocation",*args,**kwargs):
            lease=reserve(amount,purpose,*args,**kwargs)
            if purpose=="Basic CfC complete activity/autograd envelope":
                frame=self.V._ACTIVE.get();self.assertIs(frame.view,cell);self.assertIn(frame.promise,frame.owner._outputs)
                with self.ledger._transaction()as db:
                    row=db.execute("SELECT bytes,state FROM leases WHERE token=?",(lease._lease.token,)).fetchone()
                self.assertEqual(row,(amount,"pending"));self.assertGreaterEqual(amount,262144)
                with self.assertRaises(RuntimeError):domain.close()
                with self.assertRaises(RuntimeError):domain.checkpoint_source()
                with self.assertRaises(RuntimeError):cell(x,state)
                with self.assertRaises(RuntimeError):frame.promise.close()
                self.assertEqual(domain._phase,"ready");seen.append(lease._lease.token)
                ctypes.c_uint32.from_address(state.data_ptr()).value^=1 # Real non-versioned source drift; never rebaseline.
            return lease
        with patch.object(self.policy,"reserve_ram",side_effect=inspect),self.torch.no_grad(),self.assertRaisesRegex(RuntimeError,"raw bytes"):
            cell(x,state)
        self.assertEqual(len(seen),1)
        for _name,owner in domain.owners:owner.retry_cleanup()
        self.assertEqual(cell._frames,[])
        # A DIFFERENT actual Source: candidate has already been consumed and
        # closed when gate's real admission raw-edits that earlier canonical
        # owner. Do not restore/rebaseline corrupted learned bytes; this is
        # refusal + exact resource disposal, never a resumed-source claim.
        x,state=self.activity(cell);tampered=[];candidate,gate,_tau=self.V.require_basic_cfc(cell)[1]
        def earlier_owner(amount,purpose="native RAM allocation",*args,**kwargs):
            lease=reserve(amount,purpose,*args,**kwargs)
            if(purpose=="Basic CPU original activity/scratch full-touch"and gate._active_source is not None and not tampered):
                self.assertIsNone(candidate._active_source)
                self.assertTrue(self.V._ACTIVE.get().promise.storages) # Actual candidate output already exists.
                tampered.append(candidate._canonical_state)
                ctypes.c_uint8.from_address(candidate._basic_codes.data_ptr()).value^=1
            return lease
        with patch.object(self.policy,"reserve_ram",side_effect=earlier_owner),self.torch.no_grad(),\
                self.assertRaisesRegex(RuntimeError,"three-owner learned family"):
            cell(x,state)
        self.assertEqual(len(tampered),1);self.assertIs(candidate._canonical_state,tampered[0])
        self.assertNotEqual(candidate._digests(),candidate._canonical_digest)
        gc.collect()
        for _name,owner in domain.owners:owner.retry_cleanup()
        self.assertEqual(cell._frames,[])

    def test_canonical_ram_return_ack_and_output_alias_release_ack_keep_same_custody(self):
        domain,cell=self.born();x,state=self.activity(cell);caught=[]
        canonical=self.O.ResourcePolicy.reserve_ram.__code__
        def trace(frame,event,arg):
            if(frame.f_code is canonical and event=="return"and frame.f_locals.get("operation")=="Basic CfC complete activity/autograd envelope"and not caught):
                caught.append(frame.f_locals["lease"]);raise OSError("CfC canonical RETURN ACK lost")
            return trace
        sys.settrace(trace)
        try:
            with self.torch.no_grad(),self.assertRaisesRegex(OSError,"RETURN ACK"):cell(x,state)
        finally:sys.settrace(None)
        self.assertEqual(len(caught),1)
        for _name,owner in domain.owners:owner.retry_cleanup()
        with self.ledger._transaction()as db:self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?",(caught[0].token,)).fetchone())
        # Real CHILD Source.close ACK loss: its modes must remain the actual
        # top modes, not be popped by a composite Tracker/finally. No forward
        # retry/effects are permitted; only that exact child cleanup resumes.
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        baseline_mode=_get_current_dispatch_mode();reserve=self.policy.reserve_ram;children=[];lost_child=[]
        def child_admission(amount,purpose="native RAM allocation",*args,**kwargs):
            lease=reserve(amount,purpose,*args,**kwargs)
            candidate=self.V.require_basic_cfc(cell)[1][0]
            if purpose=="Basic CPU original activity/scratch full-touch"and candidate._active_source is not None and not children:
                source=candidate._active_source;children.append(source);release=lease.release
                def child_ack():
                    release()
                    if not lost_child:lost_child.append(True);raise OSError("CfC child Source.close ACK lost")
                self.stack.enter_context(patch.object(lease,"release",side_effect=child_ack))
            return lease
        with patch.object(self.policy,"reserve_ram",side_effect=child_admission),self.torch.no_grad(),self.assertRaises(RuntimeError)as failure:
            cell(x,state)
        self.assertEqual(len(children),1);source=children[0];failed_frame=failure.exception.retirement_owner
        self.assertIs(failed_frame.pending_child,source);self.assertTrue(source._fence.active)
        self.assertTrue(source._cfc_family_fence.active)
        last=source._extra_fence if source._extra_fence is not None else source._cfc_family_fence
        self.assertIs(_get_current_dispatch_mode(),last.mode)
        self.assertEqual(self.torch.arange(3,dtype=self.torch.float32).tolist(),[0.,1.,2.]) # No unrelated-mode poison.
        with self.torch.no_grad(),self.assertRaises(RuntimeError):source._owner._basic_codes.zero_()
        failed_frame.retry_cleanup();self.assertTrue(source._closed);self.assertTrue(failed_frame.retired)
        self.assertIs(_get_current_dispatch_mode(),baseline_mode);self.assertIsNone(source._owner._active_source)
        with self.torch.no_grad():output=cell(x,state)
        alias=output.view(-1);frame=cell._frames[-1];promise=frame.promise;output=None;gc.collect()
        frame.owner.retry_cleanup();self.assertIsNotNone(promise.lease)
        token=promise.lease._lease.token;release=promise.lease.release;lost=[];alias=None;gc.collect()
        def acknowledgement():
            release()
            if not lost:lost.append(True);raise OSError("CfC actual activity release ACK lost")
        with patch.object(promise.lease,"release",side_effect=acknowledgement),self.assertRaises(RuntimeError):frame.owner.retry_cleanup()
        self.assertIsNotNone(promise.lease);frame.owner.retry_cleanup();self.assertTrue(frame.retired)
        with self.ledger._transaction()as db:self.assertIsNone(db.execute("SELECT 1 FROM leases WHERE token=?",(token,)).fetchone())
        self.assertEqual(cell._frames,[])

    def test_private_namespace_restores_original_three_owners_rng_and_adopted_activity(self):
        domain,cell=self.born();x,state=self.activity(cell)
        with self.torch.no_grad():output=cell(x,state)
        original_data=domain.adopt_cfc_activity(cell,output);output=None
        raw=[owner._digests()for _name,owner in domain.owners];rng=domain._rng_state();head=domain._learning_head
        ns=self.N.BasicTrainingNamespace.prepare(domain,self.directory/"private",cancelled=lambda:False);self.namespaces.append(ns)
        private=ns.private_domain;self.train_cell(private,cell)
        with self.torch.no_grad():trial=cell(x,private.cfc_activity(cell),.5)
        private.adopt_cfc_activity(cell,trial);trial=None;gc.collect();ns.close()
        self.assertEqual([owner._digests()for _name,owner in domain.owners],raw)
        self.assertTrue(self.torch.equal(domain._rng_state(),rng));self.assertIs(domain._learning_head,head)
        self.assertIs(domain.cfc_activity(cell),original_data)
        original_data=x=state=None;domain.discard_cfc_activity()
