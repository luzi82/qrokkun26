import copy
import tarfile
import pytest
import torch
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v31 import core
from qrokkun_ai.v42 import learner, run, roles, adapter, fingerprint, protocol, teacher, supervise

@pytest.fixture
def models():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(91)
        student=PlayerV35(8); t=PlayerV35(8).eval().requires_grad_(False)
    return student,t

@pytest.fixture
def batch(models):
    s,_=models
    p=torch.zeros(3,6); b=torch.zeros(3,64,4); pad=torch.ones(3,64,dtype=torch.bool)
    with torch.no_grad():
        d,v=s(p,b,pad); a=d.logits.argmax(-1)
    return dict(player=p,bullets=b,pad=pad,actions=a,old_log_probs=d.log_prob(a),values=v,
                returns=torch.tensor([1.,2.,3.]),advantages=torch.tensor([-.5,0.,.5]))

def test_gae_is_original():
    from qrokkun_ai.v40.learner import assemble_batch
    assert learner.assemble_batch is assemble_batch

def test_backend_is_original(): assert learner.train is core.train

def test_hard_soft_t1(models,batch):
    _,t=models
    expected=t.forward_policy(batch['player'],batch['bullets'],batch['pad'])
    learner.add_targets(batch,t)
    assert torch.equal(batch['expert_actions'],expected.logits.argmax(-1))
    assert torch.allclose(batch['expert_logits'].softmax(-1),expected.probs)

def test_targets_detached(models,batch):
    learner.add_targets(batch,models[1]); assert not batch['expert_logits'].requires_grad

def test_actor_only(models,batch,monkeypatch):
    def fail(*a): raise AssertionError('critic called')
    monkeypatch.setattr(models[1],'forward_value',fail)
    monkeypatch.setattr(models[1].value_body,'forward',fail)
    learner.add_targets(batch,models[1])

def test_no_sampling(models,batch,monkeypatch):
    def fail(*a,**k): raise AssertionError('sample called')
    monkeypatch.setattr(torch.distributions.Categorical,'sample',fail)
    learner.add_targets(batch,models[1])

def test_reject_unfrozen(models,batch):
    models[1].requires_grad_(True)
    with pytest.raises(ValueError): learner.add_targets(batch,models[1])

def test_reject_training(models,batch):
    models[1].train()
    with pytest.raises(ValueError): learner.add_targets(batch,models[1])

def test_student_update_manual_equivalence(models,batch,monkeypatch):
    s,t=models; other=copy.deepcopy(s); before=copy.deepcopy(t.state_dict())
    def fail(*a,**k): raise AssertionError('kinematic labels called')
    monkeypatch.setattr(core,'compute_kinematic_expert_targets',fail)
    manual=dict(batch)
    with torch.no_grad():
        d=t.forward_policy(batch['player'],batch['bullets'],batch['pad'])
        manual.update(expert_logits=d.logits,expert_actions=d.logits.argmax(-1))
    learner.add_targets(batch,t)
    oa,oc=core.optimizers(s); aa,cc=core.optimizers(other)
    result=learner.train(s,oa,oc,batch,generator=torch.Generator().manual_seed(7))
    core.train(other,aa,cc,manual,generator=torch.Generator().manual_seed(7),dagger_weight=1.,ppo_weight=.3,entropy_coef=.005)
    assert all(torch.equal(v,other.state_dict()[k]) for k,v in s.state_dict().items())
    assert all(torch.equal(v,t.state_dict()[k]) for k,v in before.items())
    assert all(p.grad is None for p in t.parameters())
    assert run.adam_steps(oa)==run.adam_steps(oc)==4
    assert result['n_samples']==3
    assert any(not torch.equal(v,other.state_dict()[k]) for k,v in before.items())

def test_no_tensor_alias(models):
    s,t=models; assert not {p.data_ptr() for p in s.parameters()} & {p.data_ptr() for p in t.parameters()}

def test_role_modules():
    assert roles.stage_module('Pv42','train')=='qrokkun_ai.v42.run'
    assert roles.stage_module('Pv42','final')=='qrokkun_ai.v42.final'

def test_role_contract():
    assert roles.arm_contract('Pv42')['teacher_enabled'] is True
    assert run.arm_hyperparameters('Pv42')['ppo']==.3

def test_old_role_rejected():
    with pytest.raises(ValueError): roles.arm_package('Pv40')

def test_cli_teacher_required():
    with pytest.raises(SystemExit): run.parser().parse_args([])

def test_teacher_identity():
    teacher.validate_identity(roles.arm_contract('Pv42')['teacher'])
    with pytest.raises(ValueError): teacher.validate_identity({})

def test_closure_inventory():
    from qrokkun_ai.v40.fingerprint import source_files
    assert set(source_files())<=set(fingerprint.source_files())
    assert all('tests' not in p.parts for p in fingerprint.source_files())

def test_archive(tmp_path):
    dst=tmp_path/'source.tar'; protocol.archive_source('a'*40,dst)
    with tarfile.open(dst) as a:
        assert set(a.getnames())=={str(p.relative_to(fingerprint.ROOT)) for p in fingerprint.source_files()}
        assert a.pax_headers['qrokkun.source_commit']=='a'*40

def test_pool_binding_and_stats(monkeypatch,tmp_path):
    from qrokkun_ai.v40 import adapter as base
    seen={}
    def init(self,*a,**kw):
        seen.update(worker=base.worker,kwargs=kw)
        self.worker_init_info=[{'source_tree_sha':fingerprint.source_digest()}]
    monkeypatch.setattr(base.EpisodePool,'__init__',init)
    adapter.EpisodePool(root=tmp_path,stats_path=tmp_path/'stats.json')
    assert seen['worker'] is adapter.worker
    assert seen['kwargs']['stats_path']==tmp_path/'stats.json'

def test_runtime_digest():
    with adapter.runtime(): assert core.source_digest()==fingerprint.source_digest()

def test_supervisor_cli(monkeypatch,tmp_path):
    args=[]
    for k in ('control-dir','out-dir','scratch','source-commit','stop-path','spawner-checkpoint','control-pins','teacher-checkpoint','reference-dir'):
        args+=['--'+k,'x']
    a=supervise.parser().parse_args(args+['--role','Pv42','--deadline-epoch','1'])
    assert a.teacher_checkpoint=='x'
    import time
    from qrokkun_ai.v42 import final
    a.out_dir=str(tmp_path/'run'); a.stop_path=str(tmp_path/'STOP'); a.deadline_epoch=time.time()+5000
    (tmp_path/'run.launcher').mkdir()
    captured=[]
    class Child:
        pid=123; returncode=0
        def poll(self): return 0
    def popen(argv,**kw): captured.append(argv); return Child()
    monkeypatch.setattr(supervise.subprocess,'Popen',popen)
    monkeypatch.setattr(supervise,'cuda_idle',lambda a:None)
    monkeypatch.setattr(final,'closure',lambda *a:None)
    assert supervise.stage_controller(a)==0
    assert [args[2] for args in captured]==['qrokkun_ai.v42.run','qrokkun_ai.v42.final']
    assert all(args[args.index('--teacher-checkpoint')+1]=='x' for args in captured)


@pytest.fixture
def payload(models,monkeypatch):
    from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256
    from qrokkun_ai.v40.protocol import OLD_DIGEST
    t=models[1]
    expected=copy.deepcopy(roles.arm_contract('Pv42'))
    expected['teacher']['state_sha']=state_dict_sha256(t.state_dict())
    monkeypatch.setattr(teacher,'arm_contract',lambda role:expected)
    return dict(schema='pv37_checkpoint_v2',arm='Pv37m',environment='Gv36',update=160,completed_updates=160,
                source_tree_sha=OLD_DIGEST,architecture=copy.deepcopy(t).requires_grad_(True).architecture_metadata(),model=t.state_dict())

def test_synthetic_strict_teacher(payload):
    rng=torch.get_rng_state().clone()
    net=teacher.validate_payload(payload,hidden=8)
    assert torch.equal(rng,torch.get_rng_state())
    assert not net.training and all(not p.requires_grad for p in net.parameters())

def test_teacher_wrong_metadata(payload):
    payload['environment']='Gv39'
    with pytest.raises(ValueError): teacher.validate_payload(payload,hidden=8)

def test_teacher_wrong_state(payload):
    payload['model']=dict(payload['model']); payload['model'].pop('policy_head.bias')
    with pytest.raises(RuntimeError): teacher.validate_payload(payload,hidden=8)

def test_local_copy_before_load(payload,tmp_path,monkeypatch):
    from qrokkun_ai.v24.core import file_hash
    src=tmp_path/'input.pt'; scratch=tmp_path/'scratch'; scratch.mkdir()
    torch.save(payload,src)
    contract=copy.deepcopy(teacher.arm_contract('Pv42')); contract['teacher']['file_sha']=file_hash(src)
    monkeypatch.setattr(teacher,'arm_contract',lambda role:contract)
    original=teacher.validate_payload
    monkeypatch.setattr(teacher,'validate_payload',lambda p:original(p,hidden=8))
    load=torch.load; seen=[]
    def capture(path,**kw):
        seen.append(Path(path)); return load(path,**kw)
    from pathlib import Path
    monkeypatch.setattr(torch,'load',capture)
    result=teacher.load_teacher(src,scratch)
    assert seen==[result.local] and result.local.parent==scratch and result.local!=src
    teacher.verify_teacher(result)


def test_spawn_worker_identity_without_process(monkeypatch):
    messages=[]
    class Conn:
        def send(self, message): messages.append(message)
    def original(conn,*args,search,root):
        with adapter.old.runtime(search,root):
            conn.send(('ready',dict(pid=123)))
            conn.send(('stats',dict(pid=123)))
    monkeypatch.setattr(adapter,'_ORIGINAL_WORKER',original)
    adapter.worker(Conn(),search=False,root=None)
    assert all(row[1]['source_tree_sha']==fingerprint.source_digest() for row in messages)
