import importlib.util
import pytest
import torch
from qrokkun_ai.v47.initialization import random_player_v47, actor_state_sha, critic_state_sha
from qrokkun_ai.v47 import learner, protocol
from qrokkun_ai.v47.roles import stage_module, arm_contract
from qrokkun_ai.v21.agents.player_v21 import state_dict_sha256

@pytest.fixture
def net(): return random_player_v47()

@pytest.fixture
def obs():
    return torch.zeros(3,6), torch.zeros(3,64,4), torch.ones(3,64,dtype=torch.bool)

def test_initial_identity(net):
    assert state_dict_sha256(net.state_dict()) == 'fd355475c38bdfcd065c13bd5d1b92ddb33327f3533f08baedb92b788fc05fb0'

def test_rng_isolation():
    before=torch.get_rng_state().clone(); random_player_v47(); assert torch.equal(before,torch.get_rng_state())

def test_old_tensor_identity(net):
    from qrokkun_ai.v35.initialization import random_player
    assert all(torch.equal(v,random_player().state_dict()[k]) for k,v in net.state_dict().items())

def test_metadata_strict(net):
    assert net.from_metadata(net.architecture_metadata()).in_dim == 344
    bad=net.architecture_metadata(); bad['hidden']=256
    with pytest.raises(ValueError): net.from_metadata(bad)

def test_features(net,obs):
    assert net.features(*obs).shape == (3,344)

def test_mask(net,obs):
    p,b,m=obs; a=net.features(p,b,m); b.fill_(2); assert torch.equal(a,net.features(p,b,m))

def test_raw_slot64(net,obs):
    p,b,m=obs; m[:,-1]=False; b[:,-1,0]=1
    assert (net.features(p,b,m)[:,258] == 1).all()

def test_precompute_equivalence(net,obs):
    f,u=net.precompute_inputs(*obs); a,v=net(*obs); d,w=net.forward_from_precomputed(obs[0],f,obs[2],u)
    assert torch.equal(a.logits,d.logits) and torch.equal(v,w)

def test_ownership(net):
    a={id(x) for x in net.actor_parameters()}; c={id(x) for x in net.critic_parameters()}
    assert a and c and not a&c and a|c == {id(x) for x in net.parameters()}

def test_adam(net):
    a,c=learner.optimizers(net); assert not a.state and not c.state
    assert a.defaults['lr']==.0003 and c.defaults['lr']==.001 and a.defaults['eps']==1e-8

def test_teacher_identity():
    from qrokkun_ai.v46.teacher import compute_teacher_v46
    assert learner.compute_teacher_v46 is compute_teacher_v46

def test_episode_identity():
    from qrokkun_ai.v47.episode import run_episode
    from qrokkun_ai.v46.episode import run_episode as old
    assert run_episode is old

def test_stages():
    for stage in ('train','final'):
        assert importlib.util.find_spec(stage_module('Pv47',stage))
    with pytest.raises(ValueError): stage_module('Pv46','train')

def test_recipe():
    c=arm_contract('Pv47'); assert (c['updates'],c['workers'],c['episodes'],c['cap'])==(1000,10,20,7200)
    assert c['rng_offsets']['perm_seed_base']==27000017

def test_schedule():
    assert len(protocol.SCHEDULE)==101 and protocol.RL_SCHEDULE[0]==10
    assert protocol.training_seeds(1000)[-1]==119999

def test_cli():
    from qrokkun_ai.v47.run import parser
    from qrokkun_ai.v47.supervise import parser as supervisor
    args=[]
    for k in ('out-dir','source-commit','spawner-checkpoint','control-dir','control-pins','scratch','stop-path'): args += ['--'+k,'literal']
    args += ['--deadline-epoch','1']
    assert parser().parse_args(args).source_commit=='literal'
    assert supervisor().parse_args(args+['--role','Pv47']).role=='Pv47'

def test_source():
    from qrokkun_ai.v47.fingerprint import source_files,source_digest
    paths=source_files(); assert all('tests' not in p.parts for p in paths)
    assert any(str(p).endswith('v46/teacher.py') for p in paths)
    assert len(source_digest())==64

def test_learner_update(net,obs):
    import numpy as np
    from types import SimpleNamespace
    p,b,m=obs
    ep=SimpleNamespace(player=p.numpy(),bullets=b.numpy(),pad=m.numpy(),actions=np.zeros(3,dtype=np.int64),log_probs=np.zeros(3,dtype=np.float32),values=np.zeros(3,dtype=np.float32),frames=3,rewards=np.ones(3,dtype=np.float32),dones=np.array([False,False,True]),bootstrap_value=0.)
    batch=learner.assemble_batch([ep],net,'cpu',chunk_size=2)
    assert batch['teacher_weights'].mean().item()==1
    a,c=learner.optimizers(net); before=(actor_state_sha(net),critic_state_sha(net))
    metrics=learner.train(net,a,c,batch,generator=torch.Generator().manual_seed(17),epochs=1,minibatch=2)
    assert metrics['n_steps']==2
    assert before[0]!=actor_state_sha(net) and before[1]!=critic_state_sha(net)

def test_supervisor_actual_argv():
    from types import SimpleNamespace
    from qrokkun_ai.v47.supervise import stage_argv
    from qrokkun_ai.v47.run import parser
    a=SimpleNamespace(role='Pv47')
    common=[]
    for k in ('out-dir','source-commit','spawner-checkpoint','control-dir','control-pins','scratch','stop-path'): common += ['--'+k,'literal']
    for stage in ('train','final'):
        command=stage_argv(a,stage,42,common)
        assert command[2]==stage_module('Pv47',stage)
        assert parser().parse_args(command[3:]).deadline_epoch==42

def test_worker_template_runtime():
    from qrokkun_ai.v47.adapter import runtime
    from qrokkun_ai.v31 import core
    from qrokkun_ai.v47.model import PlayerV47
    from qrokkun_ai.v46.episode import run_episode
    with runtime():
        assert isinstance(core.PlayerV21(),PlayerV47)
        assert core.run_episode is run_episode

def test_control_rejects_old_schema(tmp_path):
    import json
    path=tmp_path/'pins.json'
    path.write_text(json.dumps({'schema':'pv40_control_pins_v1','control_dir':str(tmp_path),'pins':{}}))
    with pytest.raises(ValueError,match='control identity'):
        protocol.consume_control(tmp_path,path)
