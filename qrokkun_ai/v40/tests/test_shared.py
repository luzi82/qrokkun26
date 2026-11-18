import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from qrokkun_ai.v31 import core
from qrokkun_ai.v35.model import PlayerV35
from qrokkun_ai.v35.initialization import random_player
from qrokkun_ai.v40 import learner, protocol, run

def fixture():
    torch.manual_seed(3)
    net=PlayerV35(hidden=8)
    slot={k:np.zeros((2,*shape),dtype=dtype) for k,shape,dtype in core.TRAJ_FIELDS}
    slot['pad'][:]=True; slot['rewards'][:]=[1.,-.5]; slot['values'][:]=[.2,.4]
    ep=core.EpisodeTrajectory(seed=1,frames=2,terminated=False,censored=True,truncated=True,bootstrap_value=.7,elapsed=2/60,**slot)
    return net,ep

def batch(net,ep): return learner.assemble_batch([ep],net,'cpu')

def test_fixed_semantics():
    from qrokkun_ai.v40.run import arm_hyperparameters
    for role,w in [('Pv40',.3),('Pv41',1.)]:
        h=arm_hyperparameters(role)
        assert h['ppo']==w and h['entropy']==.005
        assert not any(k in h for k in ('dagger','hard','soft'))

def test_gae_exact_old(monkeypatch):
    net,ep=fixture()
    def labels(p,b,m,**kw): return torch.zeros(len(p),dtype=torch.long),torch.zeros(len(p),9)
    monkeypatch.setattr(core,'compute_kinematic_expert_targets',labels)
    old=core.assemble_batch([ep],net,'cpu')
    monkeypatch.setattr(core,'compute_kinematic_expert_targets',lambda *a,**k:pytest.fail('teacher called'))
    new=batch(net,ep)
    assert set(new)==set(old)-{'expert_actions','expert_logits'}
    for k in new: assert torch.equal(new[k],old[k]),k

def test_terminal_bootstrap_ignored():
    n,e=fixture(); e.dones[-1]=True; e.truncated=False
    a=batch(n,e); e.bootstrap_value=999
    assert torch.equal(a['returns'],batch(n,e)['returns'])

def test_empty_batch():
    with pytest.raises(ValueError): learner.assemble_batch([],PlayerV35(8),'cpu')

def test_old_ministep():
    n,e=fixture(); other=copy.deepcopy(n); b=batch(n,e)
    old=dict(b,expert_actions=torch.zeros(2,dtype=torch.long),expert_logits=torch.zeros(2,9))
    a,c=core.optimizers(n); oa,oc=core.optimizers(other)
    m=learner.train(n,a,c,b,generator=torch.Generator().manual_seed(27))
    ref=core.train(other,oa,oc,old,generator=torch.Generator().manual_seed(27),dagger_weight=0,ppo_weight=.3)
    for k,v in n.state_dict().items(): assert torch.equal(v,other.state_dict()[k]),k
    for k in ('policy_loss','value_loss','approx_kl','explained_variance','n_samples'): assert m[k]==ref[k]
    for x,y in ((a,oa),(c,oc)):
        for key,state in x.state_dict()['state'].items():
            for field,value in state.items(): assert torch.equal(value,y.state_dict()['state'][key][field])

@pytest.mark.parametrize('weight',[.3,1.])
def test_manual_gradient(weight,monkeypatch):
    n,e=fixture(); b=batch(n,e); reference=copy.deepcopy(n)
    monkeypatch.setattr(learner.v21,'PPO_EPOCHS',1)
    feat=reference.features(b['player'],b['bullets'],b['pad']).detach()
    dist=torch.distributions.Categorical(logits=reference.policy_head(reference.policy_body(feat)))
    adv=b['advantages']; adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
    ratio=torch.exp(dist.log_prob(b['actions'])-b['old_log_probs'])
    loss=weight*(-torch.min(ratio*adv,ratio.clamp(.8,1.2)*adv).mean())-.005*dist.entropy().mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(reference.actor_parameters(),1.)
    value=torch.nn.functional.mse_loss(reference.value_head(reference.value_body(feat)).squeeze(-1),b['returns']); value.backward()
    torch.nn.utils.clip_grad_norm_(reference.critic_parameters(),1.)
    a=torch.optim.SGD(n.actor_parameters(),lr=0); c=torch.optim.SGD(n.critic_parameters(),lr=0)
    learner.train(n,a,c,b,generator=torch.Generator().manual_seed(1),ppo_weight=weight)
    for x,y in zip(n.parameters(),reference.parameters()): torch.testing.assert_close(x.grad,y.grad,rtol=1e-5,atol=1e-7)

def test_no_teacher_metrics():
    n,e=fixture(); a,c=core.optimizers(n)
    m=learner.train(n,a,c,batch(n,e),generator=torch.Generator().manual_seed(1))
    assert not {'dagger_loss','expert_agreement'}&m.keys()

def test_cancellation_before_update():
    n,e=fixture(); a,c=core.optimizers(n)
    with pytest.raises(InterruptedError): learner.train(n,a,c,batch(n,e),generator=torch.Generator(),stop_check=lambda:True)
    assert not a.state and not c.state

def test_nonfinite_guard():
    n,e=fixture(); b=batch(n,e); b['returns'][0]=float('nan'); a,c=core.optimizers(n)
    with pytest.raises(FloatingPointError): learner.train(n,a,c,b,generator=torch.Generator())

def test_paired_embedding_rng():
    torch.manual_seed(123); before=torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]): n=random_player(8)
    assert torch.equal(before,torch.get_rng_state())
    assert torch.count_nonzero(n.policy_body[0].weight[:,54:262])==0
    assert n.in_dim==344

def test_optimizer_ownership():
    n,_=fixture(); a,c=core.optimizers(n)
    assert not a.state and not c.state
    assert not {id(p) for p in n.actor_parameters()}&{id(p) for p in n.critic_parameters()}

def test_seed_schedule():
    assert protocol.training_seeds(1)==list(range(100000,100020))
    assert protocol.training_seeds(1000)==list(range(119980,120000))
    assert protocol.SCHEDULE==list(range(0,1001,10))

def test_control_coverage():
    assert len(protocol.expected_control_names())==215
    with pytest.raises(ValueError): protocol.require_coverage({})

def test_death_at_cap():
    protocol.validate_record(dict(frames=7200,cap_frames=7200,death=True,censored=False))
    with pytest.raises(ValueError): protocol.validate_record(dict(frames=1,cap_frames=7200,death=False,censored=True))

def test_queue_deadlines():
    from qrokkun_ai.v40.queue import deadlines
    assert deadlines(115200,0)==(57600,54000,57480)
    assert deadlines(115200,60000)==(115200,111600,115080)
    with pytest.raises(ValueError): deadlines(100,0)

def test_search_forbidden():
    from qrokkun_ai.v40.adapter import runtime
    with pytest.raises(ValueError):
        with runtime(True): pass

def test_runtime_restore():
    from qrokkun_ai.v40.adapter import runtime
    from qrokkun_ai.v40 import episode
    old=core.run_episode
    with runtime(): assert core.run_episode is episode.run_episode
    assert core.run_episode is old

def test_worker_coverage():
    from qrokkun_ai.v40.adapter import validate_worker_coverage
    validate_worker_coverage([{'pid':1},{'pid':2}],2,[1,2])
    with pytest.raises(ValueError): validate_worker_coverage([{'pid':1},{'pid':1}],2,[1,2])

def test_fingerprint_closure():
    from qrokkun_ai.v40.fingerprint import source_files,ROOT
    names={str(p.relative_to(ROOT)) for p in source_files()}
    assert {'qrokkun_ai/v40/learner.py','qrokkun_ai/v41/run.py','qrokkun_ai/v38/run.py','qrokkun_ai/v38/supervise.py','qrokkun_ai/v25/reference.json'}<=names
    assert not any('/tests/' in n or n.endswith('.md') for n in names)

def test_archive(tmp_path):
    import tarfile
    target=tmp_path/'source.tar'; protocol.archive_source('a'*40,target)
    with tarfile.open(target) as t: assert t.extractfile('qrokkun_ai/v40/learner.py').read()==Path(learner.__file__).read_bytes()
    with pytest.raises(ValueError): protocol.archive_source('bad',tmp_path/'bad.tar')

def test_thin_wrapper(monkeypatch):
    from qrokkun_ai.v41 import run as wrapper
    monkeypatch.setattr(wrapper,'shared_main',lambda argv,role:(argv,role))
    assert wrapper.main(['--help'])==(['--help'],'Pv41')

def test_spawn_normal(tmp_path):
    from qrokkun_ai.v40.adapter import EpisodePool
    from qrokkun_ai.v24.core import Spawner
    from qrokkun_ai.v40.episode import LearnedEnv
    assert LearnedEnv(lambda obs:0,seed=1).elapsed==0
    n,_=fixture(); s=Spawner().eval().requires_grad_(False)
    pool=EpisodePool(p_template=n,s_cpu=s,max_slots=3,max_cap=2,workers=1,pin_cores='off',root=tmp_path/'cache',stats_path=tmp_path/'workers.json')
    try:
        pool.sync_weights(n.state_dict(),policy_version=0)
        rows=pool.collect([1,2,3],2,validation=False)
        assert [e.seed for e in rows]==[1,2,3]
        assert all(e.frames==2 and not e.demos for e in rows)
        stats=pool.shutdown_and_stats()
        assert stats[0]['tasks']==3 and stats[0]['frozen_S_verified'] and not stats[0]['cuda_initialized']
    finally: pool.close()

def test_cli_fixed_defaults():
    p=run.parser()
    with pytest.raises(SystemExit) as error: p.parse_args(['--episodes','40'])
    assert error.value.code==2

def test_paired_saved_roles():
    rows=[dict(seed=s,frames=60) for s in protocol.FINAL_SEEDS]
    observed=protocol.paired([dict(r,frames=120) for r in rows],rows)
    assert observed['mean_seconds_difference']==1 and observed['ci95']==[1,1]
    assert observed['bootstrap_samples']==10000 and observed['bootstrap_seed']==17

def test_preflight_rejects_bad_s_before_control_or_archive(tmp_path,monkeypatch):
    from qrokkun_ai.v40 import supervise
    f=tmp_path/'s.pt'; f.write_bytes(b'tiny fixture; never loaded')
    a=SimpleNamespace(scratch=str(tmp_path),deadline_epoch=__import__('time').time()+5000,stop_path=str(tmp_path/'STOP'),smoke=False,device='cuda',spawner_checkpoint=str(f))
    monkeypatch.setattr(protocol,'consume_control',lambda *a:pytest.fail('control before S validation'))
    with pytest.raises(ValueError,match='frozen S'): supervise.preflight(a,tmp_path)

@pytest.mark.parametrize('role', ['Pv40', 'Pv41'])
def test_role_contract_and_stage_modules(role, tmp_path, monkeypatch):
    import importlib.util
    from qrokkun_ai.v40 import supervise, final
    from qrokkun_ai.v40.roles import arm_contract, stage_module
    contract = arm_contract(role)
    assert contract['ppo_weight'] == (.3 if role == 'Pv40' else 1.)
    for stage in ('train', 'final'):
        assert importlib.util.find_spec(stage_module(role, stage)) is not None
    with pytest.raises(ValueError): arm_contract('pv40')
    out = tmp_path / role
    out.with_name(out.name+'.launcher').mkdir()
    a = SimpleNamespace(out_dir=str(out), role=role, control_dir='control', source_commit='a'*40,
        spawner_checkpoint='s', control_pins='pins', scratch=str(tmp_path),
        stop_path=str(tmp_path/'STOP'), device='cpu', smoke=False,
        deadline_epoch=__import__('time').time()+10000)
    commands=[]
    class Child:
        pid=123; returncode=0
        def poll(self): return 0
    monkeypatch.setattr(supervise.subprocess, 'Popen', lambda argv, **kw: (commands.append(argv) or Child()))
    monkeypatch.setattr(final, 'closure', lambda *a: None)
    assert supervise.stage_controller(a)==0
    assert [c[2] for c in commands]==[stage_module(role,s) for s in ('train','final')]


def test_cuda_busy_blocks_launch(tmp_path, monkeypatch):
    from qrokkun_ai.v40 import supervise
    calls=[]
    def command(argv, **kw):
        calls.append((argv,kw))
        return SimpleNamespace(stdout='12345\n')
    monkeypatch.setattr(supervise.subprocess,'run',command)
    a=SimpleNamespace(out_dir=str(tmp_path/'arm'),role='Pv40',control_dir='c',source_commit='a'*40,
        spawner_checkpoint='s',control_pins='p',scratch=str(tmp_path),stop_path=str(tmp_path/'STOP'),
        device='cuda',smoke=False,deadline_epoch=__import__('time').time()+10000)
    (tmp_path/'arm.launcher').mkdir()
    monkeypatch.setattr(supervise.subprocess,'Popen',lambda *a,**kw:pytest.fail('busy GPU launched'))
    assert supervise.stage_controller(a)==1
    assert len(calls)==1 and '--query-compute-apps=pid' in calls[0][0]
    assert calls[0][1]['check'] and calls[0][1]['capture_output'] and calls[0][1]['timeout']>0
    assert 'busy' in (tmp_path/'arm.launcher'/'controller.json').read_text()


def test_queue_hkt_and_comparison_stop(tmp_path, monkeypatch):
    import json
    from datetime import datetime, timezone
    from zoneinfo import ZoneInfo
    from qrokkun_ai.v40 import queue, compare
    stop=tmp_path/'STOP'; reads=[]; launches=[]
    monkeypatch.setattr(queue.time,'time',lambda:0.)
    monkeypatch.setattr(queue,'freeze_control',lambda *a:None)
    monkeypatch.setattr(queue,'preflight',lambda *a:None)
    monkeypatch.setattr(queue,'supervise_owned',lambda argv,*a:(launches.append(argv) or {'success':True}))
    def read(root,name):
        reads.append(name)
        stop.write_text('stop')
        return {'arm':'Pv40'}
    monkeypatch.setattr(compare,'read',read)
    q=tmp_path/'queue'
    args=[]
    for key,value in dict(queue_dir=q,runs_dir=tmp_path/'runs',control_dir='c',scratch=tmp_path,source_commit='a'*40,stop_path=stop,spawner_checkpoint='s').items():
        args+=['--'+key.replace('_','-'),str(value)]
    with pytest.raises(InterruptedError): queue.main(args)
    record=json.loads((q/'queue.json').read_text())
    assert len(launches)==2 and reads==['manifest.json']
    assert record['status']=='failed' and record['owner_stop']==['owner STOP']
    assert not (q/'comparison.json').exists()
    stamp=datetime.fromtimestamp(0,ZoneInfo('Asia/Hong_Kong')).strftime('%Y%m%d-%H%M%S')
    assert Path(record['arms'][0]['out_dir']).name==stamp+'-pv40'
    assert record['timezone']=='Asia/Hong_Kong'
