"""Frozen GAT fitting recipe with sample-specific 13-column conditioning."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
import copy
import random
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from src.common import SEED,require,aupr,write_json,write_table
from models.StartGATE_backbone import MutationCentricGAT,AnnotationConditioner
from models.graph_ablation_ops import apply_feature_mask, shuffled_positions, shuffle_edge_pairs, topology


DEFAULT_TRAINING_CONFIG = {
    'model': {
        'hidden_dim': 128,
        'num_layers': 2,
        'heads': 4,
        'dropout': 0.5,
        'conditioner_hidden_dim': 64,
        'conditioner_dropout': 0.5,
        'use_mutation_identity': False,
        'use_dynamic_attention': False,
        'asymmetric': False,
        'multipath_readout': False,
    },
    'optimizer': {
        'learning_rate': 1e-4,
        'weight_decay': 5e-4,
    },
    'training': {
        'batch_size': 32,
        'label_smoothing': 0.1,
        'gradient_clip_norm': 1.0,
        'max_rounds': 100,
        'patience': 15,
    },
}


def normalize_training_config(config=None):
    import copy
    result = copy.deepcopy(DEFAULT_TRAINING_CONFIG)
    for section in result:
        if config and section in config:
            result[section].update(config[section])
    model = result['model']
    training = result['training']
    require(model['hidden_dim'] > 0 and model['num_layers'] > 0 and model['heads'] > 0,
            'model dimensions must be positive')
    require(model['hidden_dim'] % model['heads'] == 0,
            'hidden_dim must be divisible by heads')
    require(0 <= model['dropout'] < 1 and 0 <= model['conditioner_dropout'] < 1,
            'dropout must be in [0, 1)')
    require(result['optimizer']['learning_rate'] > 0 and result['optimizer']['weight_decay'] >= 0,
            'optimizer values are invalid')
    require(training['batch_size'] > 0 and training['max_rounds'] > 0 and training['patience'] > 0,
            'training counts must be positive')
    require(0 <= training['label_smoothing'] < 1 and training['gradient_clip_norm'] > 0,
            'training regularization values are invalid')
    return result

def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True

def fit_annotation(values,indices):
    require(values.ndim == 2 and values.shape[1] == 13, 'expected thirteen annotation columns')
    x=np.asarray(values[indices],dtype=np.float64);count=np.isfinite(x).sum(0)
    require(not np.isinf(x).any(),'infinite annotation')
    mean=np.nansum(x,axis=0)/np.maximum(count,1)
    filled=np.where(np.isfinite(x),x,mean);std=filled.std(0).clip(1e-6)
    # Structurally unavailable or train-empty columns are disabled in ALL splits.
    active=count>0
    return dict(mean=mean.tolist(),std=std.tolist(),active=active.tolist(),observed_count=count.tolist(),train_indices=list(map(int,indices)))

def transform_annotation(values,state):
    mean=np.asarray(state['mean']);std=np.asarray(state['std']);active=np.asarray(state['active'])
    require(values.ndim == 2 and values.shape[1] == 13 and mean.shape == std.shape == active.shape == (13,),
            'expected thirteen annotation columns in inputs and normalization')
    filled=np.where(np.isfinite(values),values,mean)
    return np.where(active,(filled-mean)/std,0).astype(np.float32)

def fit_gpn(values,indices):
    total=np.zeros(768,np.float64);squares=np.zeros(768,np.float64);count=0
    for i in indices:
        x=np.asarray(values[i],np.float64);require(x.shape==(128,768) and np.isfinite(x).all(),'GPN normalization data')
        total+=x.sum(0);squares+=(x*x).sum(0);count+=128
    mean=total/count;std=np.sqrt(np.maximum(squares/count-mean*mean,0)).clip(1e-6)
    return dict(mean=mean.astype(np.float32).tolist(),std=std.astype(np.float32).tolist(),train_indices=list(map(int,indices)))

class Graphs(torch.utils.data.Dataset):
    def __init__(self,rows,arrays,indices,gpn_state,annotation=None,labels=True,variant_config=None):
        self.rows=rows;self.arrays=arrays;self.indices=list(indices);self.mean=np.array(gpn_state['mean'],np.float32);self.std=np.array(gpn_state['std'],np.float32)
        self.annotation=annotation;self.labels=labels
        self.variant_config = variant_config or {
            'topology': 'frozen',
            'shuffle_edge_attributes': False,
            'shuffle_positions': False,
            'perturbation_seed': 20230226,
        }
    def __len__(self):return len(self.indices)
    def __getitem__(self,item):
        i=self.indices[item];w=self.rows[i];order=np.asarray(w['graph_node_window_indices']);L=len(order)
        mask=np.asarray(w['graph_node_observed_mask'],bool);cm=np.asarray(w['graph_node_calm_token_indices'])>=0
        gpn=(self.arrays['gpn'][i,order]-self.mean)/self.std
        x=np.concatenate([gpn,self.arrays['hyena'][i,order],self.arrays['calm'][i,order]],axis=-1).astype(np.float32)
        x[~mask]=0;x[~cm,1024:]=0
        edges=np.asarray(w['edge_index'],dtype=np.int64).reshape(-1,2).T
        flank=np.asarray(w['edge_flank_nodes'],dtype=int)
        attrs=self.arrays['coevolution'][i,order[flank]]
        ev=cm[flank]&cm[0]
        signed=np.asarray(w['graph_signed_positions'])
        window_position=order.copy()
        node_role=np.where(signed<0,1,np.where(signed>0,2,0))
        variant = self.variant_config
        if variant.get('shuffle_edge_attributes'):
            attrs=shuffle_edge_pairs(attrs, w['variant_id'], variant.get('perturbation_seed', 20230226))
        if variant.get('shuffle_positions'):
            signed, window_position, node_role = shuffled_positions(
                signed, window_position, node_role, w['variant_id'], variant.get('perturbation_seed', 20230226))
        if variant.get('topology') in ('star_no_edge_attr', 'chain_no_edge_attr'):
            edges, attrs, ev = topology(L, cm, variant['topology'])
        ref=np.zeros((L,4),np.float32);alt=ref.copy();ref[0,'ACGT'.index(w['transcript_ref'])]=1;alt[0,'ACGT'.index(w['transcript_alt'])]=1
        sub=np.full(L,-1,dtype=np.int64);sub[0]=[(a,b) for a in 'ACGT' for b in 'ACGT' if a!=b].index((w['transcript_ref'],w['transcript_alt']))
        data=Data(x=torch.from_numpy(x),edge_index=torch.tensor(edges),edge_attr=torch.tensor(np.array(attrs)),num_nodes=L,
            center_mask=torch.arange(L)==0,node_role=torch.tensor(node_role),
            signed_position=torch.tensor(signed),window_position=torch.tensor(window_position),calm_mask=torch.tensor(cm),edge_valid=torch.tensor(ev),
            ref_one_hot=torch.from_numpy(ref),alt_one_hot=torch.from_numpy(alt),substitution_id=torch.tensor(sub),observed_mask=torch.tensor(mask))
        if self.labels:data.y=torch.tensor([w['Label']],dtype=torch.long)
        if self.annotation is not None:data.annotation_features=torch.tensor(self.annotation[i:i+1])
        return data

class Model(torch.nn.Module):
    def __init__(self,length,corrected,training_config=None,variant_config=None):
        super().__init__()
        require(corrected is True, 'corrected13 requires annotation conditioning')
        config = normalize_training_config(training_config)
        model = config['model']
        self.variant_config = variant_config or {'annotation_mode': 'conditioned13', 'feature_mask': (True, True, True)}
        self.backbone=MutationCentricGAT(1792,442,model['hidden_dim'],model['num_layers'],model['heads'],model['dropout'],
            modality_dims=[768,256,768], use_mutation_identity=model['use_mutation_identity'],
            use_dynamic_attention=model['use_dynamic_attention'], asymmetric=model['asymmetric'],
            multipath_readout=model['multipath_readout'],
            use_edge_features=bool(self.variant_config.get('use_edge_features', True)),
            use_calm=False,window_length=length)
        self.conditioner=AnnotationConditioner([768,256,768],13,model['conditioner_hidden_dim'],model['conditioner_dropout'])
    def forward(self,b):
        if self.variant_config.get('annotation_mode', 'conditioned13') == 'conditioned13':
            x=self.conditioner(b.x,b.annotation_features,b.batch)
        else:
            x=b.x
        mask = self.variant_config.get('feature_mask', (True, True, True))
        if not all(mask):
            x = x.clone()
            if not mask[0]: x[:, :768] = 0
            if not mask[1]: x[:, 768:1024] = 0
            if not mask[2]: x[:, 1024:1792] = 0
        # Biases in conditioning must not turn absent amino acids into measured features.
        x=torch.cat([x[:,:1024],x[:,1024:]*b.calm_mask.unsqueeze(-1)],dim=-1)*b.observed_mask.unsqueeze(-1)
        keys=('node_role','signed_position','center_mask','ref_one_hot','alt_one_hot','substitution_id','window_position','calm_mask','edge_valid')
        return self.backbone(
            x, b.edge_index, b.edge_attr, b.batch,
            modality_mask=torch.tensor(mask, dtype=torch.bool, device=x.device),
            **{k: getattr(b, k) for k in keys},
        )['classification']

def loader(dataset,shuffle,batch_size=32):return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(SEED))

@torch.no_grad()
def predict(model,dataset,device,batch_size=32):
    model.eval();values=[]
    for b in loader(dataset,False,batch_size):
        logits=model(b.to(device));require(bool(torch.isfinite(logits).all()),'nonfinite inference')
        values.extend(logits.softmax(1)[:,1].cpu().tolist())
    require(len(values)==len(dataset),'prediction coverage');return np.asarray(values)

def fit(rows,arrays,annotation,length,corrected,train,valid,rounds,device,folder,training_config=None,
        max_rounds=None,variant_config=None):
    require(corrected is True and annotation is not None, 'corrected13 requires annotation conditioning')
    config = normalize_training_config(training_config)
    model_config = config['model']
    training = config['training']
    optimizer_config = config['optimizer']
    if max_rounds is not None:
        require(max_rounds > 0, 'max_rounds must be positive')
        training['max_rounds'] = int(max_rounds)
    seed_all();gstate=fit_gpn(arrays['gpn128'],train);astate=fit_annotation(annotation,train)
    ann=transform_annotation(annotation,astate)
    write_json(folder/'normalization.json',dict(gpn=gstate,annotation=astate))
    model=Model(length,corrected,config,variant_config).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=optimizer_config['learning_rate'],weight_decay=optimizer_config['weight_decay'])
    ds=Graphs(rows,arrays,train,gstate,ann,variant_config=variant_config);batches=loader(ds,True,training['batch_size'])
    vd=Graphs(rows,arrays,valid,gstate,ann,labels=False,variant_config=variant_config) if valid is not None else None
    history=[];best=-float('inf');best_round=0;best_state=None
    require((valid is None)==(rounds is not None),'selection/refit stage mismatch')
    total_rounds = rounds if rounds is not None else training['max_rounds']
    for epoch in range(1,total_rounds+1):
        model.train();total=0;count=0
        for b in batches:
            b=b.to(device);optimizer.zero_grad();logits=model(b)
            loss=torch.nn.functional.cross_entropy(logits,b.y,label_smoothing=training['label_smoothing'])
            require(bool(torch.isfinite(loss)),'nonfinite loss');loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),training['gradient_clip_norm'],error_if_nonfinite=True);optimizer.step()
            total+=float(loss.detach())*b.num_graphs;count+=b.num_graphs
        score=aupr([rows[i]['Label'] for i in valid],predict(model,vd,device,training['batch_size'])) if vd is not None else None
        history.append(dict(round=epoch,train_loss=total/count,validation_AUPR=score))
        print('round=%d loss=%.6f validation_AUPR=%s'%(epoch,total/count,score),flush=True)
        if score is not None:
            if score>best:best=score;best_round=epoch;best_state=copy.deepcopy(model.state_dict())
            if epoch-best_round>=training['patience']:break
    if vd is not None:model.load_state_dict(best_state)
    else:best_round=rounds
    torch.save(model.state_dict(),folder/'model.pt');write_table(folder/'history.csv',history,',')
    return dict(selected_rounds=best_round,best_validation_AUPR=best if vd is not None else None,epochs_run=len(history),training_config=config)

def load_fit(rows,arrays,annotation,length,corrected,folder,indices,device,training_config=None,variant_config=None):
    from src.common import read_json
    require(corrected is True and annotation is not None, 'corrected13 requires annotation conditioning')
    config = normalize_training_config(training_config)
    state=read_json(folder/'normalization.json');ann=transform_annotation(annotation,state['annotation'])
    model=Model(length,corrected,config,variant_config).to(device);model.load_state_dict(torch.load((folder/'model.pt' if (folder/'model.pt').exists() else folder/'StartGATE_final_model.pt'),map_location=device,weights_only=True))
    return predict(model,Graphs(rows,arrays,indices,state['gpn'],ann,labels=False,variant_config=variant_config),device,config['training']['batch_size'])
