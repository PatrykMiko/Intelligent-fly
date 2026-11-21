"""Import réel schema, provenance, pilot selection and exact resume; no downloads."""
import copy
import io
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from graphs.connectome import (FILES, POLICY, annotation_roles, coalesce_counts, file_sha256,
                               import_graph, map_edges)
from graphs import make_random_layered
from scripts.prepare_connectome import download, validate_processed, write_json
from experiments.connectome_pilot import (PROTOCOL, budget_steps, configuration, freeze, probe, train_pilot)
from train.checkpoints import load_checkpoint
from train.train import source_fingerprint


def annotations():
    rows=[{'bodyId':11,'superclass':'ol_sensory','class':'visual'},
          {'bodyId':22,'superclass':'vnc_sensory','class':'mechanosensory_proprioceptive','entryNerve':'ProLN'}]
    for i,(leg,side) in enumerate(POLICY['bit_order'][j].split('_') for j in range(6)):
        rows.append({'bodyId':100+i,'superclass':'vnc_motor','subclass':leg,'somaSide':side})
    rows += [{'bodyId':900,'superclass':'cb_intrinsic'}, {'bodyId':999,'superclass':None}]
    return rows


def test_roles_keep_isolated_and_fail_missing_output():
    rows=annotations();ids,inp,sens,mot=annotation_roles(rows[::-1])
    assert ids.tolist()==[11,22,100,101,102,103,104,105,900]
    assert ids[inp].tolist()==[11] and ids[sens].tolist()==[22]
    assert [ids[m].tolist() for m in mot]==[[100+i] for i in range(6)]
    with pytest.raises(ValueError,match='Missing'):annotation_roles(rows[1:])
    with pytest.raises(ValueError,match='duplicate'):annotation_roles(rows+[rows[0]])


def test_edge_filter_direction_duplicates_and_invalid_counts():
    ids=np.array([11,22,33])
    s,d,w=map_edges(ids,np.array([11,22,11,9,33]),np.array([22,33,22,11,999]),np.array([2,5,3,7,9]))
    s,d,w=coalesce_counts(s,d,w,len(ids))
    assert s.tolist()==[0,1] and d.tolist()==[1,2] and w.tolist()==[5,5]
    with pytest.raises(ValueError,match='positive'):
        map_edges(ids,np.array([11]),np.array([22]),np.array([0]))


def test_import_official_schema(tmp_path):
    pa=pytest.importorskip('pyarrow');import pyarrow.feather as feather
    # Explicit schema retains optional fields absent in first rows.
    fields=['bodyId','superclass','class','entryNerve','subclass','somaSide']
    rows=[{k:r.get(k) for k in fields} for r in annotations()]
    feather.write_feather(pa.Table.from_pylist(rows),tmp_path/FILES['annotations'])
    feather.write_feather(pa.table({'body':[11,22,100], 'consensus_nt':['histamine','acetylcholine','gaba']}),tmp_path/FILES['neurotransmitters'])
    feather.write_feather(pa.table({'body_pre':[11,22,22,999,11], 'body_post':[100,100,100,100,11], 'weight':[2,1,3,100,2]}),tmp_path/FILES['weights'])
    g,ids=import_graph(tmp_path,progress=lambda *a,**k:None)
    assert g.n==9 and g.n_edges==3  # retain disconnected classified neurons and self-edge
    assert set(zip(ids[g.src],ids[g.dst]))=={(11,11),(11,100),(22,100)}
    assert np.all(g.sign[g.src==0]==-1)
    assert np.allclose(np.bincount(g.dst,weights=g.mag,minlength=g.n)[[0,2]],1)
    summary=g.meta['import_summary']
    assert summary['excluded_connection_rows']==1 and summary['merged_duplicate_rows']==1
    assert summary['retained_synapses']==8 and summary['provisional_sign_neurons']==6
    assert g.meta['sources']['weights']['sha256']==file_sha256(tmp_path/FILES['weights'])


class Response(io.BytesIO):
    def __init__(self,data,status=200,headers=None):
        super().__init__(data);self.status=status;self.headers=headers or {}


@pytest.mark.parametrize('range_supported',[True,False])
def test_download_resume_and_existing_integrity(tmp_path,range_supported):
    import hashlib
    target=tmp_path/'x.feather';part=target.with_suffix('.feather.part');part.write_bytes(b'abc')
    full=b'abcdef';sha=hashlib.sha256(full).hexdigest()
    response=Response(b'def',206,{'Content-Range':'bytes 3-5/6'}) if range_supported else Response(full)
    with patch('urllib.request.urlopen',return_value=response) as request:
        download('https://example.invalid/file',target,6,sha)
        assert request.call_args.args[0].get_header('Range')=='bytes=3-'
    assert target.read_bytes()==full and not part.exists()
    with patch('urllib.request.urlopen',side_effect=AssertionError('network')):
        download('unused',target,6,sha)
    target.write_bytes(b'bad')
    with pytest.raises(ValueError,match='Istniejący'):download('unused',target,6,sha)


def test_download_does_not_publish_wrong_hash(tmp_path):
    with patch('urllib.request.urlopen',return_value=Response(b'wrong')):
        with pytest.raises(ValueError,match='hash'):download('https://example.invalid',tmp_path/'raw',5,'0'*64)
    assert not (tmp_path/'raw').exists()


def tiny_config(tmp_path,name):
    graph=make_random_layered(seed=3,n_input=3,n_sensor=3,n_hidden=8,n_hidden_layers=1,motor_per_leg=1,p_ff=1,p_rec=0,p_fb=0)
    gp=tmp_path/'tiny.npz'
    if not gp.exists():graph.save(gp)
    root=tmp_path/name;root.mkdir()
    cfg=configuration(gp,root,device='cpu',steps=4,batch=2)
    cfg['task']['seq_len']=2
    cfg['train'].update(eval_every=2,log_every=1,eval_episodes=4,num_threads=1)
    cfg['model']['inner_steps']=4
    return cfg,root


def test_probe_has_no_test_selection_and_exact_resume(tmp_path):
    cfg,root=tiny_config(tmp_path,'resume')
    protocol=copy.deepcopy(PROTOCOL);protocol.update(gains=[1.,8.],microbatches=[1,4],warmup_updates=1,timed_updates=2)
    observed=[]
    from train.evaluation import make_eval_sets as original
    def record(*a,**kw):observed.append(kw['selected']);return original(*a,**kw)
    with patch('experiments.connectome_pilot.make_eval_sets',side_effect=record):
        f=probe(cfg,root,protocol=protocol)
    assert f['status']=='feasible' and observed==[('val',)] and f['chosen_steps']==4
    assert not list(root.rglob('best.pt'))  # timing weights are discarded
    first=train_pilot(root,f,stop_after=2);assert first['status']=='interrupted'
    result=train_pilot(root,f);assert result['status']=='pilot_complete'
    assert set(result['training']['final'])=={'val'}
    cached=train_pilot(root,f);assert cached==result
    cfg2,root2=tiny_config(tmp_path,'direct');f2=copy.deepcopy(f)
    f2['config']['out_dir']=str(root2.resolve())
    train_pilot(root2,f2)
    ck=load_checkpoint(root/cfg['name']/'seed0/last.pt');ck2=load_checkpoint(root2/cfg['name']/'seed0/last.pt')
    for k in ck['model']:assert torch.equal(ck['model'][k],ck2['model'][k]),k
    assert ck['step']==4
    changed=copy.deepcopy(f);changed['config']['train']['steps']=6
    with pytest.raises(ValueError,match='Inny'):train_pilot(root,changed)


def test_budget_and_frozen_manifest(tmp_path):
    assert budget_steps(1000,60,0,0,1)==0
    assert budget_steps(1000,1,10,1,0.1)==300
    assert budget_steps(1000,0.01,0,0,12)==1000
    p=tmp_path/'suite.json';freeze(p,{'a':1});freeze(p,{'a':1})
    with pytest.raises(ValueError):freeze(p,{'a':2})
    assert json.loads(p.read_text())=={'a':1}


def test_processed_integrity(tmp_path):
    (tmp_path/'graph.npz').write_bytes(b'graph')
    write_json(tmp_path/'manifest.json',{'policy':POLICY,'artifacts':{'graph.npz':file_sha256(tmp_path/'graph.npz')}})
    validate_processed(tmp_path)
    (tmp_path/'graph.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='artefakt'):validate_processed(tmp_path)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_tiny_probe_and_training(tmp_path):
    cfg,root=tiny_config(tmp_path,'cuda');cfg['device']='cuda'
    protocol=copy.deepcopy(PROTOCOL);protocol.update(gains=[1.,8.],microbatches=[1,4],warmup_updates=1,timed_updates=2)
    result=probe(cfg,root,protocol=protocol)
    assert result['status']=='feasible'
    assert result['memory_bytes']['allocated']>0
    assert train_pilot(root,result)['status']=='pilot_complete'


def test_checkpoint_between_validations_and_progress_resume(tmp_path):
    from train.train import run
    cfg,root=tiny_config(tmp_path,'frequent')
    cfg['train'].update(steps=6,eval_every=4,checkpoint_every=1,progress=True)
    # Interrupt at the beginning of update 3, leaving a normal checkpoint at 2
    # without forcing an early validation at stop_after.
    from train.train import backward_batch as original
    calls=0
    def interrupt(*a,**kw):
        nonlocal calls
        calls+=1
        if calls==3:raise KeyboardInterrupt
        return original(*a,**kw)
    with patch('train.train.backward_batch',side_effect=interrupt):
        with pytest.raises(KeyboardInterrupt):run(cfg)
    d=root/cfg['name']/'seed0'
    ck=load_checkpoint(d/'last.pt');assert ck['step']==2 and ck['last_eval']=={}
    assert (d/'metrics.csv').read_text().startswith('step,split')
    with patch('train.train.backward_batch',wraps=original):run(cfg,resume=True)
    assert json.loads((d/'progress.json').read_text())['phase']=='complete'
    cfg2,root2=tiny_config(tmp_path,'frequent_direct');cfg2=copy.deepcopy(cfg);cfg2['out_dir']=str(root2)
    run(cfg2)
    a=load_checkpoint(d/'last.pt');b=load_checkpoint(root2/cfg2['name']/'seed0/last.pt')
    for name in a['model']:assert torch.equal(a['model'][name],b['model'][name])
