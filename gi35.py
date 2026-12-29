"""GI-35: three-class visible vehicle body damage, paired evaluation."""
import argparse, csv, hashlib, io, json, os, re, sys, time, zipfile
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image,ImageOps
from scipy.fft import dctn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import joblib

SEED=42
CLASSES=['Çizik','Göçük','Görünür yırtık / delinme']
TAX={'scratch':0,'dent':1,'tear':2,'puncture':2,'tray_son':0,'mop_lom':1,'rach':2,'thung':2}
def phash(im):
    z=dctn(np.asarray(im.convert('L').resize((32,32),Image.Resampling.LANCZOS),dtype=float),norm='ortho')[:8,:8].ravel()[1:]
    return sum(int(v>np.median(z))<<i for i,v in enumerate(z))
def getgroup(name):
    # Coarse, cautious proxy; measurement of actual vehicle/VIN groups is unavailable.
    m=re.match(r'^(\d{8})[_-](\d{2})(\d{2})\d{2}',Path(name).name)
    return 'capture-day:'+m[1] if m and 0<=int(m[2])<=23 and 0<=int(m[3])<=59 else None
def rgb(im):
    # Annotation coordinates are not used for full-frame classification.
    return ImageOps.exif_transpose(im).convert('RGB')
def canvas(im,size):
    im=ImageOps.contain(im,(size,size),Image.Resampling.BILINEAR)
    col=tuple(np.median(np.asarray(im).reshape(-1,3),axis=0).astype('uint8').tolist())
    dest=Image.new('RGB',(size,size),col); dest.paste(im,((size-im.width)//2,(size-im.height)//2))
    return dest
def prepare(zpath,out,cap,restricted=None,cap_day=0,roi=False):
    stats=Counter(); candidates=[]; boxes={}; restricted=set(restricted or [])
    with zipfile.ZipFile(zpath) as z:
        members=z.namelist()
        for part in ['train','val']:
            hit=[v for v in members if v.endswith('/coco_'+part+'.json') or v=='coco_'+part+'.json']
            if len(hit)!=1: raise ValueError('VehiDE v2 COCO JSON bulunamadı: '+part)
            co=json.loads(z.read(hit[0]))
            cat={a['id']:a['name'].strip().casefold() for a in co['categories']}
            stats.update({f'original_{part}':len(co['images'])})
            annot={}
            for an in co['annotations']:
                annot.setdefault(an['image_id'],set()).add(cat[an['category_id']])
                b=an['bbox']; key=(part,an['image_id'])
                if b[2]*b[3]>boxes.get(key,(0,None))[0]: boxes[key]=(b[2]*b[3],b)
            imgentries={}
            for entry in members:
                if '/'+part+'_images/' in '/'+entry and entry.lower().endswith(('.jpg','.jpeg','.png')):
                    key=Path(entry).name
                    if key in imgentries: raise ValueError('Aynı isimde birden fazla ZIP girdisi')
                    imgentries[key]=entry
            ordered=sorted(co['images'],key=lambda x:hashlib.sha256(f'{SEED}/{x["file_name"]}'.encode()).hexdigest())
            for im in ordered:
                types=annot.get(im['id'],set()); target={TAX.get(t,-1) for t in types}
                if len(target)!=1 or -1 in target: stats['label_excluded']+=1; continue
                y=next(iter(target)); group=getgroup(im['file_name'])
                if group is None: stats['unmatched_capture_date']+=1; continue
                if group in restricted: stats['pilot_evaluation_day_excluded']+=1; continue
                path=imgentries.get(Path(im['file_name']).name)
                if not path: stats['missing_file']+=1; continue
                bb=boxes.get((part,im['id']),(0,None))[1]
                if roi and (not bb or min(bb[2:])<12 or bb[0]<0 or bb[1]<.07*im['height'] or bb[0]+bb[2]>im['width']+.01 or bb[1]+bb[3]>im['height']+.01):
                    stats['roi_ineligible']+=1; continue
                candidates.append((path,group,y,part,bb))
        # deterministic class-stratified candidate order; audit declared benchmark subset
        rows=[]; exact={}; groups={}; counts=Counter(); perday=Counter(); hashes=[]
        candidates.sort(key=lambda r:hashlib.sha256(f'{SEED}|{r[0]}'.encode()).hexdigest())
        stats['eligible_metadata']=len(candidates)
        for path,group,y,part,bb in candidates:
            if counts[y]>=cap or (cap_day and perday[(group,y)]>=cap_day): continue
            stats['inspected']+=1
            try:
                b=z.read(path)
                with Image.open(io.BytesIO(b)) as im: im=rgb(im); im.load()
            except (OSError,ValueError,zipfile.BadZipFile):
                stats['decode_failure']+=1; continue
            if min(im.size)<64: stats['too_small']+=1; continue
            sha=hashlib.sha256(b).hexdigest()
            hh=phash(im)
            # Remove exact and near-duplicates globally before any train/test assignment.
            matches=exact.get(sha) or next(((gy,gg) for a,gy,gg in hashes if (a^hh).bit_count()<=5),None)
            if matches is not None:
                stats['exact_removed' if sha in exact else 'phash_removed']+=1
                if matches[0]!=y: stats['potential_label_conflict_removed']+=1
                continue
            exact[sha]=(y,group); hashes.append((hh,y,group))
            thumb=np.asarray(im.resize((32,32)),dtype=np.float32).mean((0,1))
            coords={}
            if roi:
                x0,y0,w,h=bb
                coords=dict(x0=max(0,int(x0-.12*w)),y0=max(int(.07*im.height),int(y0-.12*h)),x1=min(im.width,int(np.ceil(x0+1.12*w))),y1=min(im.height,int(np.ceil(y0+1.12*h))))
            rows.append(dict(path=path,group=group,y=y,original=part,width=im.width,height=im.height,r=thumb[0],g=thumb[1],b=thumb[2],**coords))
            counts[y]+=1; perday[(group,y)]+=1
    f=pd.DataFrame(rows)
    if len(f)<300 or f.y.nunique()!=3: raise RuntimeError(f'En az 300 geçerli örnek ve üç etiket gerekli: {len(f)}, {counts}')
    f=split(f,min_days=3 if cap_day else 1)
    f.to_csv(out/'manifest_LOCAL_ONLY.csv',index=False)
    stats['sample']=len(f); stats['groups']=f.group.nunique(); stats['roi']=roi; stats['per_class_day_cap']=cap_day; stats['excluded_pilot_days']=len(restricted)
    stats['groups_per_class_split']=f.groupby(['split','y']).group.nunique().unstack(fill_value=0).to_dict(orient='index')
    stats['per_class']={str(k):v for k,v in counts.items()}
    stats['split']=f.groupby('split').size().to_dict()
    stats['group_split']=f.groupby('split').group.nunique().to_dict()
    stats['class_split']=f.groupby(['split','y']).size().unstack(fill_value=0).astype(int).to_dict(orient='index')
    (out/'audit.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2))
    print('AUDIT',stats,flush=True)
    return f
def split(f,min_days=1):
    # Seven test candidates x six validation candidates; only metadata balance selects the split.
    f=f.reset_index(drop=True).copy(); y=f.y
    best=None
    for _,test in StratifiedGroupKFold(7,shuffle=True,random_state=SEED).split(f,y,f.group):
        rem=np.setdiff1d(np.arange(len(f)),test)
        for a,b in StratifiedGroupKFold(6,shuffle=True,random_state=SEED+1).split(f.iloc[rem],y.iloc[rem],f.group.iloc[rem]):
            ix=(rem[a],rem[b],test); exp=(.70,.15,.15)
            obs=np.stack([np.bincount(y.iloc[i],minlength=3) for i in ix])
            if np.min(obs)<5: continue
            if any(f.iloc[t].groupby('y').group.nunique().min()<min_days for t in ix): continue
            goal=np.outer(exp,np.bincount(y,minlength=3))
            cost=np.sum((obs-goal)**2/goal)
            if best is None or cost<best[0]: best=(cost,ix)
    if best is None: raise RuntimeError('Yeterince bağımsız ve dengeli çekim günü grubu yok.')
    for nm,ix in zip(('train','val','test'),best[1]): f.loc[ix,'split']=nm
    assert f.groupby('group').split.nunique().max()==1
    return f
def vf(im):
    from skimage.feature import hog
    return hog(np.asarray(canvas(im,128).convert('L')),orientations=9,pixels_per_cell=(16,16),cells_per_block=(2,2),block_norm='L2-Hys')
def get_arr(zpath,f):
    with zipfile.ZipFile(zpath) as z:
        ims=[]
        for row in f.itertuples():
            with Image.open(io.BytesIO(z.read(row.path))) as im:
                im=rgb(im)
                if hasattr(row,'x0'):im=im.crop((row.x0,row.y0,row.x1,row.y1))
                ims.append(np.asarray(canvas(im,160),dtype=np.uint8))
    return np.stack(ims)
def fit_models(zpath,f,out,epochs):
    import torch, torchvision
    from torchvision import transforms
    from torch import nn
    from torch.utils.data import Dataset,DataLoader
    torch.manual_seed(SEED);torch.set_num_threads(min(6,os.cpu_count() or 1))
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    a=get_arr(zpath,f); yy=f.y.to_numpy()
    ix=[np.flatnonzero(f.split.eq(s)) for s in ['train','val','test']];tr,va,te=ix
    h=np.stack([vf(Image.fromarray(im)) for im in a]); scores=[]
    def macro(i,pr): return f1_score(yy[i],pr.argmax(1),average='macro',labels=[0,1,2],zero_division=0)
    winner=None
    for depth,leaf in [(None,1),(None,3),(12,1),(12,3)]:
        model=RandomForestClassifier(n_estimators=220,max_depth=depth,min_samples_leaf=leaf,random_state=SEED,class_weight='balanced_subsample',n_jobs=6).fit(h[tr],yy[tr])
        score=macro(va,model.predict_proba(h[va]))
        scores.append({'model':'HOG+RF','setting':str((depth,leaf)),'val_macro_f1':score})
        if winner is None or score>winner[0]: winner=(score,model,depth,leaf)
    rf=winner[1]; joblib.dump(rf,out/'hog_rf.joblib',compress=3);print('RF best validation',winner[0],winner[2:],flush=True)
    w=torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    net=torchvision.models.mobilenet_v3_small(weights=w); n=net.classifier[-1].in_features
    net.classifier[-1]=nn.Linear(n,3);net=net.to(dev)
    norm=transforms.Normalize([.485,.456,.406],[.229,.224,.225])
    aug=transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomRotation(12,fill=127),transforms.ColorJitter(.14,.14,.10),transforms.ToTensor(),norm])
    eva=transforms.Compose([transforms.ToTensor(),norm])
    class DS(Dataset):
        def __init__(self,i,training): self.i=i;self.t=aug if training else eva
        def __len__(self):return len(self.i)
        def __getitem__(self,j):
            k=self.i[j]; return self.t(Image.fromarray(a[k])),int(yy[k])
    def loader(i,training=False):
        return DataLoader(DS(i,training),batch_size=32,shuffle=training,generator=torch.Generator().manual_seed(SEED),num_workers=0)
    @torch.inference_mode()
    def proba(i):
        net.eval()
        return torch.cat([net(x.to(dev)).softmax(1).cpu() for x,_ in loader(i)]).numpy()
    weight=len(tr)/(3*np.bincount(yy[tr],minlength=3))
    crit=nn.CrossEntropyLoss(weight=torch.tensor(weight,dtype=torch.float32,device=dev))
    best=-1; logs=[]
    for ep in range(epochs):
        for par in net.features.parameters(): par.requires_grad=False
        if ep>=2:
            for par in net.features[-3:].parameters():par.requires_grad=True
        if ep in (0,2):
            opt=torch.optim.AdamW([{'params':net.classifier.parameters(),'lr':.001 if ep==0 else .0004}]+([{'params':net.features[-3:].parameters(),'lr':.00012}] if ep else []),weight_decay=.0001)
        net.train();net.features.eval()
        tot=0
        for x,y in loader(tr,True):
            x=x.to(dev); y=y.to(dev);opt.zero_grad(set_to_none=True);loss=crit(net(x),y);loss.backward();opt.step();tot+=loss.item()*len(y)
        v=macro(va,proba(va)); logs.append({'epoch':ep+1,'phase':'head' if ep<2 else 'finetune','train_loss':tot/len(tr),'val_macro_f1':v}); print(logs[-1],flush=True)
        if v>best:
            best=v; torch.save(net.state_dict(),out/'mobilenetv3_small.pt')
    net.load_state_dict(torch.load(out/'mobilenetv3_small.pt',map_location=dev,weights_only=True))
    pd.DataFrame(scores).to_csv(out/'rf_validation.csv',index=False)
    pd.DataFrame(logs).to_csv(out/'mobile_history.csv',index=False)
    pt={'HOG+RF':rf.predict_proba(h[te]),'MobileNetV3':proba(te)}
    reports={}; rec=[]
    for nm,pr in pt.items():
        pp=pr.argmax(1)
        reports[nm]={'val_macro_f1':winner[0] if nm=='HOG+RF' else best,'test':classification_report(yy[te],pp,labels=[0,1,2],target_names=CLASSES,output_dict=True,zero_division=0),'matrix':confusion_matrix(yy[te],pp,labels=[0,1,2]).tolist()}
        for j,k in enumerate(te):
            rec.append({'model':nm,'case':f'T{j+1:03}','path':f.path.iloc[k],'group':f.group.iloc[k],'true':int(yy[k]),'pred':int(pp[j]),'confidence':float(max(pr[j])),'p0':float(pr[j,0]),'p1':float(pr[j,1]),'p2':float(pr[j,2])})
    rng=np.random.default_rng(SEED); gg=f.group.iloc[te].to_numpy(); indices=[np.flatnonzero(gg==u) for u in np.unique(gg)]; ds=[]
    for _ in range(1500):
        sel=np.concatenate([indices[j] for j in rng.integers(0,len(indices),size=len(indices))])
        if len(np.unique(yy[te][sel]))<3: continue
        def mf(n):return f1_score(yy[te][sel],pt[n][sel].argmax(1),labels=[0,1,2],average='macro',zero_division=0)
        ds.append(mf('MobileNetV3')-mf('HOG+RF'))
    reports['paired_group_bootstrap']={'repeats':len(ds),'delta_MobileNet_minus_RF_95':np.quantile(ds,[.025,.975]).tolist() if ds else None}
    reports['runtime']={'device':dev,'torch':torch.__version__,'torchvision':torchvision.__version__,'python':sys.version.split()[0],'seed':SEED,'input':160,'epochs':epochs,'RF_depth':winner[2],'RF_min_leaf':winner[3],'mobile_best_epoch':max(logs,key=lambda d:d['val_macro_f1'])['epoch']}
    (out/'metrics.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    pd.DataFrame(rec).to_csv(out/'predictions_LOCAL_ONLY.csv',index=False)
    print(json.dumps(reports,ensure_ascii=False),flush=True)
def infer(image,out,model):
    with Image.open(image) as im: im=canvas(rgb(im),160)
    if model=='rf':
        pr=joblib.load(out/'hog_rf.joblib').predict_proba([vf(im)])[0]
    else:
        import torch,torchvision
        from torchvision import transforms
        torch.set_num_threads(min(4,os.cpu_count() or 1))
        net=torchvision.models.mobilenet_v3_small(weights=None)
        net.classifier[-1]=torch.nn.Linear(net.classifier[-1].in_features,3)
        net.load_state_dict(torch.load(out/'mobilenetv3_small.pt',map_location='cpu',weights_only=True));net.eval()
        x=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])(im)
        with torch.inference_mode(): pr=net(x[None]).softmax(1)[0].numpy()
    print(json.dumps({'class':CLASSES[int(np.argmax(pr))],'scores':dict(zip(CLASSES,map(float,pr)))},ensure_ascii=False))
def cli():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=['audit','train','infer']);p.add_argument('--zip',default='data/vehide.zip',type=Path);p.add_argument('--out',default=Path('out'),type=Path)
    p.add_argument('--cap',type=int,default=200);p.add_argument('--cap-day',type=int,default=0);p.add_argument('--exclude-eval',type=Path);p.add_argument('--roi',action='store_true');p.add_argument('--epochs',type=int,default=6);p.add_argument('--image',type=Path);p.add_argument('--model',choices=['rf','mobile'],default='mobile')
    a=p.parse_args(); a.out.mkdir(exist_ok=True,parents=True)
    if a.task=='infer':
        if not a.image: p.error('--image gerekli')
        infer(a.image,a.out,a.model)
    else:
        old=pd.read_csv(a.exclude_eval) if a.exclude_eval else None
        ex=set(old.loc[old.split.ne('train'),'group']) if old is not None else None
        mp=a.out/'manifest_LOCAL_ONLY.csv'
        f=pd.read_csv(mp) if a.task=='train' and mp.exists() else prepare(a.zip,a.out,a.cap,ex,a.cap_day,a.roi)
        if a.task=='train':fit_models(a.zip,f,a.out,a.epochs)
if __name__=='__main__':cli()
