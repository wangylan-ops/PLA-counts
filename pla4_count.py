from pathlib import Path
from collections import deque
from PIL import Image,ImageDraw,ImageFont
import numpy as np,json,sys
ROOT=Path('/Users/yanlanwang/Documents/Codex/2026-10-28/can')
OUT=ROOT/'outputs/PLA4_foci';OUT.mkdir(exist_ok=True)
(OUT/'annotated').mkdir(exist_ok=True)
WORK=ROOT/'work/pla4';WORK.mkdir(exist_ok=True)
manifest=json.loads((ROOT/'work/pla4_manifest.json').read_text())
font=ImageFont.truetype('/System/Library/Fonts/Helvetica.ttc',22)
def blur(a,s):
 r=int(np.ceil(3*s));k=np.exp(-np.arange(-r,r+1)**2/(2*s*s));k/=k.sum()
 for axis in (0,1):a=np.apply_along_axis(lambda x:np.convolve(np.pad(x,(r,r),mode='reflect'),k,mode='valid'),axis,a)
 return a
def components(m,minsize=1):
 m=m.copy();h,w=m.shape;out=[]
 for y,x in zip(*np.where(m)):
  if not m[y,x]:continue
  q=deque([(y,x)]);m[y,x]=False;p=[]
  while q:
   yy,xx=q.popleft();p.append((yy,xx))
   for ya,xa in [(yy+1,xx),(yy-1,xx),(yy,xx+1),(yy,xx-1)]:
    if 0<=ya<h and 0<=xa<w and m[ya,xa]:m[ya,xa]=False;q.append((ya,xa))
  if len(p)>=minsize:out.append(np.array(p))
 return out
mode=sys.argv[1] if len(sys.argv)>1 else 'prepare'
if mode=='prepare':
 for rec in manifest:
  f=rec['field'];p=Path(rec['path']);blue=np.array(Image.open(p/'Image_CH4.tif').convert('RGB'));red=np.array(Image.open(p/'Image_CH3.tif').convert('RGB'));h,w=blue.shape[:2]
  # Detect white horizontal scale bar; its label is visually checked as 20 um.
  white=(blue.min(2)>180);runs=[]
  for y in range(int(.8*h),h):
   xs=np.flatnonzero(white[y]);spl=np.split(xs,np.where(np.diff(xs)>1)[0]+1)
   for z in spl:
    if len(z)>100:runs.append((len(z),y,int(z[0]),int(z[-1])))
  bar=max(runs) if runs else None
  length=bar[0] if bar else 264;scale=length/77
  b=blur(blue[:,:,2].astype(float),scale)
  small=blue[::2,::2].astype(float);bs=b[::2,::2]
  m=(bs>22)&(small[:,:,2]>2*small[:,:,0])&(small[:,:,2]>2*small[:,:,1])
  comps=components(m,150*scale**2/4)
  labs=np.zeros(m.shape,np.uint16);seeds=[]
  for i,c in enumerate(comps,1):labs[c[:,0],c[:,1]]=i;seeds.append([round(float(c[:,1].mean()*2),1),round(float(c[:,0].mean()*2),1)])
  np.savez_compressed(WORK/f'{f}_prep.npz',blue=blue,red=red,b=b,labels=labs)
  (WORK/f'{f}_config.json').write_text(json.dumps({'field':f,'scale':scale,'bar':bar,'seeds':seeds}))
  im=Image.fromarray(blue);d=ImageDraw.Draw(im)
  for i,(x,y) in enumerate(seeds,1):d.text((x,y),str(i),font=font,fill='white',stroke_width=1,stroke_fill='black')
  im.thumbnail((480,360));im.save(WORK/f'{f}_seeds.png')
  print(f,len(seeds),'bar',bar,flush=True)
else:
 overrides=json.loads((WORK/'overrides.json').read_text()) if (WORK/'overrides.json').exists() else {}
 rows=[];summary=[]
 for rec in manifest:
  if len(sys.argv)>2 and rec['field']!=sys.argv[2]:continue
  f=rec['field'];cfg=json.loads((WORK/f'{f}_config.json').read_text());z=np.load(WORK/f'{f}_prep.npz');blue=z['blue'];red=z['red'];b=z['b'];coarse=z['labels'];h,w=b.shape;scale=cfg['scale']
  lab=np.zeros((h,w),np.uint16);ri=[];idx=0
  for ci,center in enumerate(cfg['seeds'],1):
   seeds=overrides.get(f,{}).get(str(ci),[center]);coords=np.argwhere(np.repeat(np.repeat(coarse==ci,2,0),2,1));ss=np.array([(y,x) for x,y in seeds]);near=((coords[:,None,:]-ss[None,:,:])**2).sum(2).argmin(1)
   for j,seed in enumerate(ss):
    pts=coords[near==j];cut=max(22,.2*float(b[pts[:,0],pts[:,1]].max()));valid=np.zeros((h,w),bool);valid[pts[:,0],pts[:,1]]=b[pts[:,0],pts[:,1]]>cut
    chunks=components(valid,100*scale**2)
    if not chunks:continue
    pts=min(chunks,key=lambda c:((c-seed)**2).sum(1).min());idx+=1;yy,xx=pts.T;lab[yy,xx]=idx
    edge=bool(xx.min()<=3 or xx.max()>=w-4 or yy.min()<=3 or yy.max()>=h-4)
    bar=cfg['bar'];anno=False
    if bar:
     _,by,bx0,bx1=bar;anno=bool(((xx>=bx0-4)&(xx<=bx1+4)&(yy>=by-55)&(yy<=by+5)).any())
    ri.append(dict(field=f,group=f[:2],nucleus_id=idx,centroid_x_px=round(float(xx.mean()),1),centroid_y_px=round(float(yy.mean()),1),area_px=len(pts),included=not(edge or anno),exclusion_reason=';'.join(s for s,v in [('boundary',edge),('scale_annotation',anno)] if v),review_note='manual_split_touching_cluster' if len(seeds)>1 else '',mask_threshold=round(cut,2)))
  # Visually incomplete masks in weak blue signal: retain detections but exclude from means.
  for row in ri:
   if row['nucleus_id'] in {'C6-1_22':[8,11],'C8-1_30':[12]}.get(f,[]):
    row['included']=False;row['exclusion_reason']=';'.join(filter(None,[row['exclusion_reason'],'incomplete_dim_blue_mask']))
   if f in ['C6-1_22','C8-1_30']:row['review_note']=';'.join(filter(None,[row['review_note'],'field_has_dim_blue_nuclei_some_not_segmented']))
  r=red[:,:,0].astype(float);dog=blur(r,.65*scale)-blur(r,2*scale);pad=np.pad(dog,1,constant_values=-999);local=np.maximum.reduce([pad[dy:dy+h,dx:dx+w] for dy in range(3) for dx in range(3)])
  detected={}
  for th in [6,8,10]:
   ys,xs=np.where((dog==local)&(dog>=th)&(r>=25)&(lab>0));order=np.argsort(-dog[ys,xs]);kept=[];grid={};dist=3*scale
   for k in order:
    y,x=int(ys[k]),int(xs[k]);gy,gx=int(y/dist),int(x/dist)
    if any((y-a)**2+(x-c)**2<dist**2 for iy in range(gy-1,gy+2) for ix in range(gx-1,gx+2) for a,c in grid.get((iy,ix),[])):continue
    kept.append((y,x));grid.setdefault((gy,gx),[]).append((y,x))
   detected[th]=kept
   counts=np.bincount([lab[y,x] for y,x in kept],minlength=idx+1)
   for row in ri:row['foci_count' if th==8 else f'foci_threshold{th}']=int(counts[row['nucleus_id']])
  for row in ri:
   mask=lab==row['nucleus_id'];row['red_saturated_fraction']=round(float((r[mask]>=255).mean()),5)
  vals=[v['foci_count'] for v in ri if v['included']]
  s=dict(field=f,group=f[:2],candidate_nuclei=len(ri),included_nuclei=len(vals),excluded_nuclei=len(ri)-len(vals),total_foci=sum(vals),mean_foci_per_nucleus=round(float(np.mean(vals)),3) if vals else None,sd=round(float(np.std(vals,ddof=1)),3) if len(vals)>1 else None,median=float(np.median(vals)) if vals else None,threshold6_total=sum(v['foci_threshold6'] for v in ri if v['included']),threshold10_total=sum(v['foci_threshold10'] for v in ri if v['included']),scale_bar_pixels=cfg['bar'][0] if cfg['bar'] else None)
  summary.append(s);rows+=ri
  base=np.clip(blue.astype(int)+red.astype(int),0,255).astype(np.uint8);bound=(lab>0)&((lab!=np.roll(lab,1,0))|(lab!=np.roll(lab,-1,0))|(lab!=np.roll(lab,1,1))|(lab!=np.roll(lab,-1,1)));base[bound]=[0,255,255];im=Image.fromarray(base);d=ImageDraw.Draw(im)
  for y,x in detected[8]:d.ellipse((x-5,y-5,x+5,y+5),outline='yellow',width=1)
  for row in ri:
   x,y=row['centroid_x_px'],row['centroid_y_px'];d.text((max(0,min(w-110,x-25)),max(0,y-20)),f"{row['nucleus_id']}: {row['foci_count']}"+('*' if not row['included'] else ''),font=font,fill='white',stroke_width=2,stroke_fill='black')
  im.save(OUT/'annotated'/f'{f}.png');im.thumbnail((480,360));im.save(WORK/f'{f}_review.png');np.savez_compressed(WORK/f'{f}_results.npz',labels=lab,peaks=np.array(detected[8]))
  (WORK/f'{f}_rows.json').write_text(json.dumps(ri));print(json.dumps(s),flush=True)
 if len(sys.argv)>2:
  old=json.loads((WORK/'results.json').read_text());old['nuclei']=[r for r in old['nuclei'] if r['field']!=sys.argv[2]]+rows;old['summary']=[r for r in old['summary'] if r['field']!=sys.argv[2]]+summary
  (WORK/'results.json').write_text(json.dumps(old,indent=2))
 else:(WORK/'results.json').write_text(json.dumps({'nuclei':rows,'summary':summary},indent=2))
