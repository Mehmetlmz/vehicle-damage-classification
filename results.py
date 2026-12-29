"""Aggregate figures safe for academic sharing; local visual evidence excluded."""
import argparse, io, json, zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np,pandas as pd
from PIL import Image,ImageOps
from gi35 import CLASSES
blue='#315D98'; mint='#007D71'; ink='#13283D'; gray='#50677B'; sand='#AE6840'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
def make(root,zp):
    f=pd.read_csv(root/'manifest_LOCAL_ONLY.csv'); m=json.loads((root/'metrics.json').read_text()); h=pd.read_csv(root/'mobile_history.csv')
    q=pd.read_csv(root/'predictions_LOCAL_ONLY.csv')
    charts=root/'grafikler'; charts.mkdir(exist_ok=True)
    def s(fig,name):
        fig.tight_layout();fig.savefig(charts/(name+'.png'),dpi=160,bbox_inches='tight',facecolor='white');plt.close(fig)
    labels=['Çizik','Göçük','Yırtık /\ndelinme']; specs=[('train','Eğitim',blue),('val','Doğrulama',sand),('test','Test',mint)]
    fig,ax=plt.subplots(figsize=(7.6,3.0));bottom=np.zeros(3)
    for sp,name,col in specs:
        v=f[f.split.eq(sp)].y.value_counts().reindex([0,1,2],fill_value=0)
        ax.bar(labels,v,bottom=bottom,color=col,label=name,width=.62);bottom+=v.to_numpy()
    ax.set(ylabel='Görsel sayısı',title='Sınıf ve küme dağılımı');ax.legend(frameon=False,ncol=3);ax.grid(axis='y',alpha=.2)
    s(fig,'01_sinif_split')
    fig,aa=plt.subplots(1,2,figsize=(8,2.8))
    aa[0].scatter(f.width,f.height,s=10,color=blue,alpha=.30);aa[0].set(xlabel='Genişlik (piksel)',ylabel='Yükseklik (piksel)',title='Ham çözünürlük')
    aa[1].hist(f.width/f.height,bins=18,color=mint,edgecolor='white');aa[1].set(xlabel='Genişlik / yükseklik',ylabel='Görsel sayısı',title='En-boy oranı')
    s(fig,'02_cozunurluk')
    fig,ax=plt.subplots(figsize=(7.6,2.7));ax.boxplot([f[k] for k in 'rgb'],tick_labels=['Kırmızı','Yeşil','Mavi'],patch_artist=True,boxprops={'facecolor':'#CDE6EE'},medianprops={'color':mint,'linewidth':2});ax.set(ylabel='Ortalama kanal yoğunluğu (0–255)',title='Görüntü başına RGB kanal ortalamaları');ax.grid(axis='y',alpha=.2);s(fig,'03_rgb')
    fig,axs=plt.subplots(1,2,figsize=(8,3.2)); vmax=max(np.array(m[n]['matrix']).max() for n in ['HOG+RF','MobileNetV3'])
    for ax,n in zip(axs,['HOG+RF','MobileNetV3']):
        cc=np.array(m[n]['matrix']); ax.imshow(cc,vmin=0,vmax=vmax,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=labels,yticklabels=labels,xlabel='Tahmin',title=n)
        for i,j in np.ndindex(3,3):ax.text(j,i,int(cc[i,j]),ha='center',va='center',fontweight='bold',color='white' if cc[i,j]>.54*vmax else ink)
    axs[0].set_ylabel('Gerçek');s(fig,'04_karisiklik_matrisi')
    fig,ax=plt.subplots(figsize=(7.6,2.8));ax.plot(h.epoch,h.val_macro_f1,'o-',color=mint,lw=2);ax.axvline(2.5,ls='--',color=gray);ax.set(xlabel='Epok',ylabel='Doğrulama Macro-F1',xticks=h.epoch,title='MobileNetV3: sınıflandırma başlığı → ince ayar');ax.grid(axis='y',alpha=.2);s(fig,'05_ogrenme')
    fig,ax=plt.subplots(figsize=(7.6,2.8));xx=np.arange(3)
    for j,(n,col) in enumerate([('HOG+RF',blue),('MobileNetV3',mint)]):
        vals=[m[n]['test'][k]['recall'] for k in CLASSES];ax.bar(xx+(.19 if j else -.19),vals,width=.34,color=col,label=n)
        for i,v in enumerate(vals):ax.text(xx[i]+(.19 if j else -.19),v+.026,f'{v:.2f}',ha='center',fontsize=8)
    ax.set(xticks=xx,xticklabels=labels,ylim=(0,1.12),ylabel='Recall',title='Sınıf bazlı duyarlılık (test)');ax.legend(frameon=False,ncol=2);ax.grid(axis='y',alpha=.2);s(fig,'06_recall')
    # Deterministic error display, prefer different confusion pairs and distinct capture days.
    better=max(['HOG+RF','MobileNetV3'],key=lambda n:m[n]['val_macro_f1'])
    err=q[q.model.eq(better)&q.true.ne(q.pred)].sort_values(['confidence','case'],ascending=[False,True])
    cases=[];used=set(); grp=set()
    for flag in [True,False]:
        for _, row in err.iterrows():
            pair=(row.true,row.pred)
            if row['case'] in {v['case'] for v in cases} or len(cases)>=5:continue
            if flag and (pair in used or row.group in grp):continue
            cases.append(row);used.add(pair);grp.add(row.group)
    sel=pd.DataFrame(cases); sel.to_csv(root/'errors_LOCAL_ONLY.csv',index=False)
    # Local visual review only, never part of ZIP. Can be viewed by an authorized licensee after download.
    if cases:
        with zipfile.ZipFile(zp) as z:
            fig,ax=plt.subplots(2,3,figsize=(11,6))
            for k,a in enumerate(ax.flat):
                a.axis('off')
                if k>=len(cases):continue
                row=cases[k]
                with Image.open(io.BytesIO(z.read(row.path))) as im:
                    crop=ImageOps.exif_transpose(im).convert('RGB')
                    r=f.loc[f.path.eq(row.path)].iloc[0]
                    if 'x0' in r: crop=crop.crop((int(r.x0),int(r.y0),int(r.x1),int(r.y1)))
                    a.imshow(crop)
                a.set_title(f'{row["case"]} | {labels[row.true]} → {labels[row.pred]} | {row.confidence:.2f}',fontsize=9)
            fig.tight_layout();fig.savefig(root/'visual_review_LOCAL_ONLY.png',dpi=125);plt.close(fig)
    q.drop(columns=['path','group']).to_csv(root/'test_tahminleri_anonim.csv',index=False)
    print('Validation-choice error cases',better)
    print(sel[['case','true','pred','confidence']].to_string(index=False))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=Path('out'));a.add_argument('--zip',type=Path,default=Path('data/vehide.zip'))
    b=a.parse_args(); make(b.out,b.zip)
