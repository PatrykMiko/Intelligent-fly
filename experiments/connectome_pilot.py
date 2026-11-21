"""Pełny MaleCNS: import -> pomiar CUDA -> jeden wznawialny pilotaż (bez testów końcowych).
python -m experiments.connectome_pilot --stage all --device cuda
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import gc
import math
import sys
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
import yaml

from graphs import GraphSpec
from graphs.diagnostics import graph_report
from models import build_model_from_cfg, count_params
from scripts.prepare_connectome import lock, prepare, read_json, validate_processed, write_json
from task import Splits, TaskConfig, make_batch
from train.checkpoints import atomic_save, load_checkpoint
from train.diagnostics import diagnose
from train.evaluation import evaluate, make_eval_sets, to_torch
from train.train import backward_batch, build_optimizer, load_config, run, runtime_info, source_fingerprint
from experiments.worker_monitor import watch_worker

PROTOCOL = {
    'version': 2, 'gains': [1.0, 2.0, 4.0, 8.0], 'max_saturation': 0.15,
    'min_input_effect': 1e-8, 'microbatches': [1, 8, 32, 128],
    'memory_fraction': 0.80, 'warmup_updates': 1, 'timed_updates': 3,
    'selection': 'largest feasible microbatch; highest gain passing train-only signal and saturation checks',
    'scope': 'single-seed development pilot on full classified MaleCNS; no test-based selection',
    'sparse_backend': 'fixed_csr', 'stage_processes': 'fresh_process_per_stage',
}


def configuration(graph_path, root, *, device='cuda', steps=1000, batch=64):
    return {'name':'rate_full_malecns_pilot','seed':0,'device':device,'out_dir':str(Path(root).resolve()),
            'task':{'seq_len':16,'screen_encoding':'binary','screen_noise':0.0,'legs_mode':'teacher',
                    'held_x':6,'held_states':6,'val_frac':0.05,'test_frac':0.1,'split_seed':0},
            'model':{'name':'rate','inner_steps':8,'act':'tanh','init_gain':8.0,'reset_each_step':True,
                     'sparse_backend':'fixed_csr',
                     'reset_chunk_size':1,'graph':{'kind':'npz','path':str(Path(graph_path).resolve())}},
            'train':{'steps':steps,'batch_size':batch,'microbatch_size':1,'lr':0.003,'lr_schedule':'constant',
                     'weight_decay':0.05,'gain_lr_scale':1.0,'dynamics_lr_scale':1.0,'grad_clip':1.0,
                     'eval_every':25,'log_every':1,'checkpoint_every':5,'progress':True,'eval_episodes':512,'eval_chunk':1,
                     'eval_protocol':'independent_v2','evaluate_tests':False,'diagnostic_batch_size':1,'num_threads':10}}


def freeze(path, value):
    if Path(path).exists():
        if read_json(path) != value: raise ValueError(f'Inny kod/protokół/konfiguracja: {path}; użyj nowego --root')
    else: write_json(path,value)


def synchronize(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def memory(device):
    if not str(device).startswith('cuda'): return {'allocated':0,'reserved':0,'total':0}
    return {'allocated':torch.cuda.max_memory_allocated(device),'reserved':torch.cuda.max_memory_reserved(device),
            'total':torch.cuda.get_device_properties(device).total_memory}


def clear_memory(device):
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)


def budget_steps(requested, step_seconds, val_seconds, save_seconds, max_hours, eval_every=100, checkpoint_every=None):
    # Development cap selected by cost only, never by validation quality.
    saves = math.ceil(eval_every/(checkpoint_every or eval_every)) + 1
    unit = eval_every*step_seconds + val_seconds + saves*save_seconds
    possible = math.floor(max_hours*3600/unit)*eval_every if unit > 0 else requested
    return min(requested,possible)


def probe(cfg, root, *, max_hours=12.0, protocol=None):
    protocol=protocol or PROTOCOL; root=Path(root); dev=cfg['device']
    def activity(phase,**values):
        write_json(root/'activity.json',{'stage':'probe','phase':phase,'updated_unix':time.time(),**values})
    activity('building_graph')
    torch.set_num_threads(cfg['train']['num_threads']); torch.manual_seed(cfg['seed'])
    clear_memory(dev)
    g=GraphSpec.load(cfg['model']['graph']['path'])
    reach=graph_report(g,cfg['model']['inner_steps'])
    if not reach['all_legs_receive_both_inputs']:
        result={'status':'needs_review','reason':'inputs cannot reach all leg groups within inner_steps','reachability':reach}
        write_json(root/'feasibility.json',result); return result
    print('Budowa modelu pełnego grafu; może potrwać kilka minut.',flush=True)
    model=build_model_from_cfg(cfg,graph=g).to(dev)
    initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    task=TaskConfig(**cfg['task']); splits=Splits(task)
    rng=np.random.default_rng(76543)
    diagnostic=to_torch(make_batch(splits,'train',4,task,rng),dev)
    # Independent real training examples, not test sets or invented pixels.
    other=to_torch(make_batch(splits,'train',4,task,rng),dev)
    diagnostic={k:v[:,:1] for k,v in diagnostic.items()}
    other={k:v[:,:1] for k,v in other.items()}
    gains=[]
    for gain in protocol['gains']:
        activity('calibration',gain=gain)
        model.load_state_dict(initial)
        with torch.no_grad():
            model.gain.fill_(gain)
            stats=diagnose(model,diagnostic)
            base=model(diagnostic['screens'],diagnostic['legs_in'])
            screen=model(other['screens'],diagnostic['legs_in'])
            state=model(diagnostic['screens'],other['legs_in'])
            screen_effect=(base-screen).abs().mean((0,1)).cpu().tolist()
            state_effect=(base-state).abs().mean((0,1)).cpu().tolist()
        row={'gain':gain,'saturation':stats['saturation'],'screen_effect_by_bit':screen_effect,'state_effect_by_bit':state_effect}
        row['passed']=(all(math.isfinite(v) for v in [stats['saturation'],*screen_effect,*state_effect])
                       and stats['saturation']<=protocol['max_saturation']
                       and min(screen_effect+state_effect)>protocol['min_input_effect'])
        gains.append(row);print('Kalibracja:',row,flush=True)
    feasible=[row for row in gains if row['passed']]
    if not feasible:
        result={'status':'needs_review','reason':'no gain passed input-effect/saturation checks','calibration':gains}
        write_json(root/'feasibility.json',result);return result
    gain=max(r['gain'] for r in feasible)
    rows=[];selected=None
    for chunk in protocol['microbatches']:
        activity('microbatch_probe',microbatch=chunk)
        clear_memory(dev);model.load_state_dict(initial);model.reset_chunk_size=chunk
        with torch.no_grad():model.gain.fill_(gain)
        opt=build_optimizer(model,cfg['train'])
        try:
            # Probe one chunk, including backward and AdamW state allocation.
            b=to_torch(make_batch(splits,'train',max(1,math.ceil(chunk/task.seq_len)),task,rng),dev)
            opt.zero_grad(set_to_none=True)
            loss=backward_batch(model,b,chunk)
            norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True));opt.step()
            synchronize(dev);mem=memory(dev)
            ok=math.isfinite(loss) and all(torch.isfinite(p).all().item() for p in model.parameters())
            ok=ok and (not mem['total'] or mem['reserved']<=protocol['memory_fraction']*mem['total'])
            rows.append({'microbatch':chunk,'passed':ok,'loss':loss,'grad_norm':norm,'memory_bytes':mem})
            if ok:selected=chunk
        except torch.cuda.OutOfMemoryError:
            rows.append({'microbatch':chunk,'passed':False,'reason':'CUDA OOM'})
            ok=False
        finally:
            opt.zero_grad(set_to_none=True);del opt
            if 'b' in locals():del b
        print('Porcjowanie:',rows[-1],flush=True)
        if not ok:break
    if selected is None:
        result={'status':'needs_review','reason':'no feasible training microbatch','calibration':gains,'microbatches':rows}
        write_json(root/'feasibility.json',result);return result
    clear_memory(dev);model.load_state_dict(initial);model.reset_chunk_size=selected
    with torch.no_grad():model.gain.fill_(gain)
    opt=build_optimizer(model,cfg['train']);durations=[]
    print(f'Pomiar pełnych aktualizacji: batch={cfg["train"]["batch_size"]}, microbatch={selected}, gain={gain}',flush=True)
    for i in range(protocol['warmup_updates']+protocol['timed_updates']):
        activity('timed_update',index=i+1)
        synchronize(dev);t=time.perf_counter()
        b=to_torch(make_batch(splits,'train',cfg['train']['batch_size'],task,rng),dev)
        opt.zero_grad(set_to_none=True);loss=backward_batch(model,b,selected,
            lambda phase,done,total: activity(phase,index=i+1,instructions_complete=done,instructions_total=total))
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);opt.step();synchronize(dev)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise FloatingPointError('Niefinitywne parametry w pomiarze pełnej aktualizacji')
        elapsed=time.perf_counter()-t
        if i>=protocol['warmup_updates']:durations.append(elapsed)
        print(f'  pomiar {i+1}: {elapsed:.2f} s, loss={loss:.5f}',flush=True)
    sets=make_eval_sets(splits,task,cfg['train']['eval_episodes'],'cpu',cfg['train']['eval_protocol'],selected=('val',))
    activity('validation_timing')
    synchronize(dev);t=time.perf_counter();evaluate(model,sets['val'],cfg['train']['eval_chunk']);diagnose(model,diagnostic)
    synchronize(dev);val_seconds=time.perf_counter()-t
    # Includes writing model + optimizer, not the large fixed graph copied once at run start.
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='.checkpoint-probe-',dir=root) as tmp:
        atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict()},Path(tmp)/'probe.pt')
    synchronize(dev);save_seconds=time.perf_counter()-t;mem=memory(dev)
    step_seconds=float(np.median(durations))
    steps=budget_steps(cfg['train']['steps'],step_seconds,val_seconds,save_seconds,max_hours,cfg['train']['eval_every'],
                       cfg['train'].get('checkpoint_every'))
    chosen=copy.deepcopy(cfg);chosen['model'].update(init_gain=gain,reset_chunk_size=selected)
    chosen['train'].update(microbatch_size=selected,steps=steps)
    ok=steps>=cfg['train']['eval_every'] and (not mem['total'] or mem['reserved']<=protocol['memory_fraction']*mem['total'])
    result={'status':'feasible' if ok else 'needs_review','reason':'cost and memory check',
            'source_sha256':source_fingerprint(),'graph_sha256':g.fingerprint(),'runtime':runtime_info(torch.device(dev)),
            'protocol':protocol,'calibration':gains,'microbatches':rows,'memory_bytes':mem,'n_params':count_params(model),
            'step_seconds_median':step_seconds,'step_seconds_samples':durations,'validation_seconds':val_seconds,
            'checkpoint_seconds':save_seconds,'requested_steps':cfg['train']['steps'],'chosen_steps':steps,
            'estimated_pilot_hours':(steps*step_seconds+(steps//cfg['train']['eval_every'])*val_seconds
                +(steps//cfg['train'].get('checkpoint_every',cfg['train']['eval_every'])+steps//cfg['train']['eval_every'])*save_seconds)/3600,
            'estimate_note':'estimate excludes import, initial graph copy, pauses and thermal slowdown; not a hard wall-time limit',
            'config':chosen}
    write_json(root/'feasibility.json',result)
    activity('complete')
    return result


def train_pilot(root, feasibility, *, stop_after=None):
    root=Path(root)
    if feasibility['status']!='feasible': raise ValueError('Pomiar wymaga analizy; nie uruchamiam treningu')
    if feasibility['source_sha256']!=source_fingerprint():raise ValueError('Kod zmieniony od pomiaru')
    cfg=feasibility['config'];freeze(root/'pilot_selection.json',{'config':cfg,'source_sha256':source_fingerprint(),
                                                              'graph_sha256':feasibility['graph_sha256']})
    directory=root/cfg['name']/f"seed{cfg['seed']}"
    if (directory/'results.json').exists():
        result=read_json(directory/'results.json')
        ck=load_checkpoint(directory/'last.pt')
        if (load_config(directory/'config.yaml')!=cfg or result['source_sha256']!=source_fingerprint()
                or result['graph_sha256']!=feasibility['graph_sha256'] or result['steps']!=cfg['train']['steps']
                or result['status']!='complete' or ck['cfg']!=cfg or ck['step']!=result['steps']
                or ck['source_sha256']!=source_fingerprint()
                or ck['graph_artifact']['sha256']!=feasibility['graph_sha256']
                or GraphSpec.load(directory/'graph.npz').fingerprint()!=feasibility['graph_sha256']):
            raise ValueError('Niezgodny ukończony pilotaż')
    else:
        result=run(cfg,resume=(directory/'last.pt').exists(),stop_after=stop_after)
    if result['status']!='complete':return result
    report={'status':'pilot_complete','scope':'single seed, development validation only; NOT connectome_ready',
            'training':result,'feasibility':feasibility,'next_step':'inspect learning, dynamics and cost before long confirmation series'}
    write_json(root/'pilot_report.json',report)
    lines=['# Pilotaż pełnego MaleCNS','', '**Status: pilot_complete.** Jeden model, bez końcowych testów.', '',
           f"Kroki: {result['steps']}; najlepsza walidacja: {result['best_val_exact']:.4f}; ostatnia: {result['final']['val']['exact']:.4f}.",
           f"Czas zapisany przez trening: {result['seconds']/3600:.2f} h.", '',
           'To pomiar rozwojowy; nie zalicza końcowej jakości, powtarzalności ani porównań anatomii.',
           'Następny krok: analiza train/val, telemetrii i kosztu przed długą serią.']
    (root/'report.md').write_text('\n'.join(lines)+'\n')
    return report


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',choices=['prepare','probe','train','all'],default='all')
    ap.add_argument('--data',type=Path,default=Path('data/malecns_v1'))
    ap.add_argument('--root',type=Path,default=Path('runs/connectome_pilot_v2'))
    ap.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    ap.add_argument('--steps',type=int,default=200)
    ap.add_argument('--batch',type=int,default=64)
    ap.add_argument('--max-pilot-hours',type=float,default=12.0)
    ap.add_argument('--no-progress-timeout',type=float,default=900.0)
    ap.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    a=ap.parse_args()
    if a.steps<100 or a.steps%100 or a.batch<1 or not math.isfinite(a.max_pilot_hours) or a.max_pilot_hours<=0:
        ap.error('steps musi być dodatnią wielokrotnością 100, batch i limit godzin dodatnie')
    if not math.isfinite(a.no_progress_timeout) or a.no_progress_timeout<=0:ap.error('Timeout musi być dodatni')
    if a.stage!='prepare' and a.device=='cuda' and not torch.cuda.is_available():
        ap.error('Brak CUDA w tym środowisku. Uruchom komendę na laptopie GPU; --stage prepare działa bez GPU.')
    data,root=a.data.resolve(),a.root.resolve()
    if root==data or root in data.parents or data in root.parents:ap.error('Dane i wyniki muszą mieć oddzielne katalogi')
    if a.stage=='prepare':prepare(data);return
    if root.exists() and not (root/'suite.json').exists() and any(p.name!='.pilot.lock' for p in root.iterdir()):
        ap.error('Niepusty katalog bez manifestu pilotażu; wybierz nowy --root')
    root.mkdir(parents=True,exist_ok=True)
    with (nullcontext() if a.worker else lock(root/'.pilot.lock')):
        if a.stage=='all':prepare(data)
        manifest=validate_processed(data/'processed')
        cfg=configuration(data/'processed/graph.npz',root,device=a.device,steps=a.steps,batch=a.batch)
        freeze(root/'suite.json',{'source_sha256':source_fingerprint(),'config':cfg,'protocol':PROTOCOL,
                                 'data_manifest':manifest,'max_pilot_hours':a.max_pilot_hours,
                                 'no_progress_timeout':a.no_progress_timeout})
        if not a.worker:
            stages=['probe','train'] if a.stage=='all' else [a.stage]
            for stage in stages:
                command=[sys.executable,'-u','-m','experiments.connectome_pilot','--worker','--stage',stage,
                         '--data',str(data),'--root',str(root),'--device',a.device,'--steps',str(a.steps),
                         '--batch',str(a.batch),'--max-pilot-hours',str(a.max_pilot_hours),
                         '--no-progress-timeout',str(a.no_progress_timeout)]
                watch_worker(command,root,stage,timeout=a.no_progress_timeout)
                if stage=='probe' and read_json(root/'feasibility.json')['status']!='feasible':break
            return
        write_json(root/'activity.json',{'stage':a.stage,'phase':'starting','updated_unix':time.time()})
        path=root/'feasibility.json'
        if path.exists():feasibility=read_json(path)
        elif a.stage=='train':raise ValueError('Najpierw wykonaj --stage probe lub all')
        else:feasibility=probe(cfg,root,max_hours=a.max_pilot_hours)
        print(f"Pomiar: {feasibility['status']}",flush=True)
        if feasibility['status']!='feasible':
            print(f'Analiza potrzebna przed treningiem: {path}');return
        print(f"Pilotaż: {feasibility['chosen_steps']} kroków; szacunek {feasibility['estimated_pilot_hours']:.2f} h",flush=True)
        if a.stage in ('all','train'):
            train_pilot(root,feasibility);print(f'Raport: {root}/report.md',flush=True)


if __name__=='__main__':main()
