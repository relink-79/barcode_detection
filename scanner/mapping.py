"""Visual shelf mosaic; image coordinates only, never robot/world coordinates."""
from inventory import inventory, shelf_id, bracket_inventory
from shelf_tracking import ShelfTracker
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


def gray_small(frame, width=640):
    image = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])))
    return image, cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def annotate(frame, analysis, matrix=None):
    out = frame.copy()
    def points(poly):
        p = np.asarray(poly, np.float32).reshape(-1, 1, 2)
        if matrix is not None:
            p = cv2.transform(p, matrix)
        return np.rint(p).astype(np.int32)
    for d in analysis.get('detections', []):
        x1,y1,x2,y2=d['box']
        p=points([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])
        color=(0,220,0) if d['decoded'] else (0,165,255)
        cv2.polylines(out,[p],True,color,3)
        x,y=p[0,0]
        cv2.putText(out,f"{d['label']} {d['confidence']:.2f}",(max(0,x),max(22,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2)
    for r in analysis.get('results', []):
        p=points(r['points'])
        cv2.polylines(out,[p],True,(0,255,0),3)
        x,y=p[0,0]
        cv2.putText(out,r['text'][:70],(max(0,x),max(24,y-28)),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,255,0),2)
    return out


class LiveOverlay:
    """Short-lived optical flow alignment from the analyzed image to the live image."""
    def __init__(self):
        self.source = None

    def reset(self, frame, analysis, captured):
        _,self.source=gray_small(frame)
        self.features=cv2.goodFeaturesToTrack(self.source,160,.01,8)
        self.analysis=analysis
        self.captured=captured
        self.scale=frame.shape[1]/640

    def draw(self, frame):
        if self.source is None or time.monotonic()-self.captured>0.75:
            return frame, False
        _,target=gray_small(frame)
        if self.features is None or len(self.features)<12:
            return frame, False
        q,ok,_=cv2.calcOpticalFlowPyrLK(self.source,target,self.features,None)
        if q is None: return frame,False
        back,ok2,_=cv2.calcOpticalFlowPyrLK(target,self.source,q,None)
        if back is None: return frame,False
        mask=(ok.ravel()>0)&(ok2.ravel()>0)&(np.linalg.norm(back-self.features,axis=2).ravel()<1.5)
        if mask.sum()<12: return frame,False
        mat,inliers=cv2.estimateAffinePartial2D(self.features[mask],q[mask],method=cv2.RANSAC,ransacReprojThreshold=2)
        if mat is None or inliers.sum()<10 or inliers.mean()<.6: return frame,False
        scale=np.hypot(mat[0,0],mat[0,1])
        if not .85<scale<1.18: return frame,False
        mat[:,2]*=self.scale
        return annotate(frame,self.analysis,mat),True


class Panorama:
    def __init__(self, directory, boundary=False):
        self.tracker = ShelfTracker() if boundary else None
        self.directory=Path(directory).resolve()/('route-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        self.directory.mkdir(parents=True)
        self.orb=cv2.ORB_create(nfeatures=1800)
        self.matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        self.segments=[]
        self.active=None
        self.previous=None
        self.transform=np.eye(3)
        self.failures=0
        self.last_save=0
        self.status='Starting visual panorama'
        self.preview_cropped = False
        self.preview_bounds = None
        self.observed_books = {}
        self.shelf_events = []
        self.frames=0
        self.preview=np.zeros((240,960,3),np.uint8)

    def begin(self, image, reason):
        if self.active is not None: self.save()
        self.preview_bounds = None
        self.active=dict(id=len(self.segments)+1, canvas=image.copy(), offset=[0,0], markers=[], reason=reason)
        self.segments.append(self.active)
        # Old mosaics are on disk; release their pixel buffers for long routes.
        for old in self.segments[:-1]: old['canvas']=None
        self.transform=np.eye(3)
        self.key_transform=self.transform.copy()
        self.step = np.array([image.shape[1] * .05, 0.0])
        self.last_position_frame = self.frames
        self.failures=0

    def update(self, frame, results, captured, force=False, bridge=()):
        image,gray=gray_small(frame)
        keypoints,desc=([],None) if self.tracker else self.orb.detectAndCompute(gray,None)
        self.frames+=1
        photo = f'inventory-{self.frames:06d}.jpg'
        for item in results:
            label = shelf_id(item['text'])
            if label and (not self.shelf_events or self.shelf_events[-1][1] != label):
                self.shelf_events.append((captured, label))
        new_books = [item for item in results if not shelf_id(item['text']) and item['text'] not in self.observed_books]
        if new_books:
            for item in new_books:
                self.observed_books[item['text']] = dict(text=item['text'], format=item['format'], first_seen=captured, photo=photo)
            cv2.imwrite(str(self.directory/photo), frame)
        if not self.tracker and not force and (desc is None or len(keypoints)<18):
            self.status='Panorama waiting: image needs focus / visible texture'
            if results:
                name=f'unmapped-{self.frames:06d}.jpg'
                cv2.imwrite(str(self.directory/name),frame)
                with (self.directory/'observations.jsonl').open('a') as f:
                    f.write(json.dumps(dict(time=captured,segment=None,mapped=False,photo=name,results=results),ensure_ascii=False)+'\n')
            if time.monotonic()-self.last_save>5: self.save()
            return self.preview.copy(),self.status
        accepted=False
        estimated=False
        if self.tracker:
            if self.active is None:
                self.tracker.advance(gray)
                self.begin(image, 'visual boundary tracking: start')
            else:
                transform = self.transform.copy()
                gap = False
                center = np.array([image.shape[1] / 2, image.shape[0] / 2, 1.0])
                for sample in (*bridge, gray):
                    step = self.tracker.advance(sample)
                    if step is None:
                        if force:
                            transform[:2, 2] += np.clip(self.step, -160, 160)
                            estimated = True
                        else:
                            gap = True
                            transform = np.eye(3)
                    else:
                        candidate = transform @ np.vstack((step, [0, 0, 1]))
                        self.step = ((candidate - transform) @ center)[:2]
                        transform = candidate

                # Barcode-landmark anchoring: lock/bridge frame translation using already-mapped barcodes
                sx = 640 / frame.shape[1]
                counts = {}
                for item in results:
                    counts[item['text']] = counts.get(item['text'], 0) + 1
                marker_by_text = {}
                for m in self.active['markers']:
                    marker_by_text.setdefault(m['text'], []).append(m)
                anchors = []
                for item in results:
                    txt = item['text']
                    if counts[txt] != 1:
                        continue
                    cands = marker_by_text.get(txt)
                    if not cands:
                        continue
                    p = np.mean(item['points'], axis=0) * sx
                    if len(cands) == 1:
                        m = cands[0]
                    elif not gap:
                        pred_x = transform[0, 2] + p[0]
                        m = min(cands, key=lambda c: abs(c['world'][0] - pred_x))
                        if abs(m['world'][0] - pred_x) > 350:
                            continue
                    else:
                        m = cands[-1]
                    anchors.append((m['world'][0] - p[0], m['world'][1] - p[1]))

                locked = None
                if len(anchors) >= 2:
                    arr = np.asarray(anchors, dtype=np.float64)
                    med = np.median(arr, axis=0)
                    inliers = arr[np.hypot(arr[:, 0] - med[0], arr[:, 1] - med[1]) <= 18.0]
                    if len(inliers) >= 2:
                        locked = np.median(inliers, axis=0)
                elif len(anchors) == 1:
                    ax, ay = anchors[0]
                    if not gap and np.hypot(ax - transform[0, 2], ay - transform[1, 2]) <= 40.0:
                        locked = np.array([ax, ay], dtype=np.float64)
                    elif gap and abs(ax - self.transform[0, 2]) <= 420.0 and abs(ay - self.transform[1, 2]) <= 90.0:
                        locked = np.array([ax, ay], dtype=np.float64)

                if locked is not None:
                    prev_t = self.transform[:2, 2].copy()
                    transform = np.array([[1.0, 0.0, float(locked[0])],
                                          [0.0, 1.0, float(locked[1])],
                                          [0.0, 0.0, 1.0]], dtype=np.float64)
                    self.step = transform[:2, 2] - prev_t
                    gap = False
                    estimated = False

                if gap:
                    self.begin(image, 'visual boundary tracking: new segment')
                else:
                    self.transform = transform
            accepted = True
        elif self.active is None:
            self.begin(image,'start')
            accepted=True
        elif self.previous is not None:
            old_points,old_desc=self.previous
            matches=[]
            if desc is not None and old_desc is not None and len(old_desc)>=2:
                pairs=self.matcher.knnMatch(desc,old_desc,k=2)
                matches=[a for pair in pairs if len(pair)==2 for a,b in [pair] if a.distance<.72*b.distance]
            if len(matches)>=18:
                src=np.float32([keypoints[m.queryIdx].pt for m in matches])
                dst=np.float32([old_points[m.trainIdx].pt for m in matches])
                mat,inliers=cv2.estimateAffinePartial2D(src,dst,method=cv2.RANSAC,ransacReprojThreshold=2.5)
                if mat is not None:
                    scale=np.hypot(mat[0,0],mat[0,1])
                    rotation=abs(np.arctan2(mat[1,0],mat[0,0]))
                    accepted=(inliers.sum()>=16 and inliers.mean()>.55 and .90<scale<1.1 and rotation<.18 and np.linalg.norm(mat[:,2])<image.shape[1]*.65)
                    if accepted:
                        candidate=self.transform@np.vstack([mat,[0,0,1]])
                        cumulative=np.hypot(candidate[0,0],candidate[0,1])
                        if .65<cumulative<1.55:
                            center = np.array([image.shape[1]/2, image.shape[0]/2, 1])
                            elapsed = max(1, self.frames - self.last_position_frame)
                            self.step = ((candidate - self.transform) @ center)[:2] / elapsed
                            self.transform=candidate
                        else: accepted=False
            if not accepted and force:
                elapsed = max(1, self.frames - self.last_position_frame)
                self.transform[:2, 2] += np.clip(self.step * elapsed, -160, 160)
                estimated = accepted = True
            if not accepted:
                self.failures+=1
                self.status='Tracking lost: waiting for overlap'
                if self.failures>=3:
                    self.begin(image,'overlap lost; separate segment')
                    accepted=True
        if accepted:
            self.last_position_frame = self.frames
            self.failures=0
            self.previous=(keypoints,desc)
            if estimated or self.frames==1 or np.max(np.abs(self.transform-self.key_transform))>8:
                if not self.merge(image):
                    self.begin(image,'mosaic size limit; separate segment')
                self.key_transform=self.transform.copy()
            sx=640/frame.shape[1]
            for item in results:
                p=np.mean(item['points'],axis=0)*sx
                world=self.transform@np.array([p[0],p[1],1.])
                x,y=world[:2]
                near=next((m for m in self.active['markers'] if m['text']==item['text'] and m['format']==item['format'] and np.hypot(m['world'][0]-x,m['world'][1]-y)<65),None)
                if near:
                    if self.tracker:
                        span = near.setdefault('x_range',[near['world'][0]]*2)
                        span[:] = [min(span[0],float(x)),max(span[1],float(x))]
                    near['last_seen']=captured;near['observations']+=1
                else:
                    name=f"barcode-{self.active['id']}-{len(self.active['markers'])+1}.jpg"
                    cv2.imwrite(str(self.directory/name),frame,[cv2.IMWRITE_JPEG_QUALITY,90])
                    self.active['markers'].append(dict(text=item['text'],format=item['format'],world=[float(x),float(y)],estimated=bool(estimated),first_seen=captured,last_seen=captured,observations=1,photo=name))
            self.status=f"Visual panorama: segment {self.active['id']} | {sum(len(s['markers']) for s in self.segments)} barcode locations"
            if estimated:
                self.status = 'Force panorama: estimated position | segment ' + str(self.active['id'])
            if self.preview_cropped:
                h,w = image.shape[:2]
                corners = cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),self.transform)[0]
                bounds = np.array([np.floor(corners.min(axis=0)), np.ceil(corners.max(axis=0))], dtype=int)
                if self.preview_bounds is None:
                    self.preview_bounds = bounds
                else:
                    self.preview_bounds[0] = np.minimum(self.preview_bounds[0], bounds[0])
                    self.preview_bounds[1] = np.maximum(self.preview_bounds[1], bounds[1])
            self.render_preview()
        # Log every decoded observation even if no reliable panorama placement is possible.
        if results:
            with (self.directory/'observations.jsonl').open('a') as f:
                f.write(json.dumps(dict(time=captured,segment=self.active['id'] if accepted else None,mapped=bool(accepted),results=results),ensure_ascii=False)+'\n')
        if time.monotonic()-self.last_save>5: self.save()
        return self.preview.copy(),self.status

    def merge(self,image):
        s=self.active; canvas=s['canvas']; ox,oy=s['offset']
        h,w=image.shape[:2]
        corners=cv2.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),self.transform)[0]
        x0=min(ox,int(np.floor(corners[:,0].min())))
        y0=min(oy,int(np.floor(corners[:,1].min())))
        x1=max(ox+canvas.shape[1],int(np.ceil(corners[:,0].max())))
        y1=max(oy+canvas.shape[0],int(np.ceil(corners[:,1].max())))
        if x1-x0>24000 or y1-y0>1800 or (x1-x0)*(y1-y0)>16000000: return False
        target=np.zeros((y1-y0,x1-x0,3),np.uint8)
        target[oy-y0:oy-y0+canvas.shape[0],ox-x0:ox-x0+canvas.shape[1]]=canvas
        if np.allclose(self.transform[:2,:2],np.eye(2),atol=1e-4) and np.allclose(self.transform[2],[0,0,1],atol=1e-4):
            tx, ty = int(round(self.transform[0,2])) - x0, int(round(self.transform[1,2])) - y0
            y_dst0, y_dst1 = max(0, ty), min(y1-y0, ty+h)
            x_dst0, x_dst1 = max(0, tx), min(x1-x0, tx+w)
            if y_dst1 > y_dst0 and x_dst1 > x_dst0:
                target[y_dst0:y_dst1, x_dst0:x_dst1] = image[y_dst0-ty:y_dst1-ty, x_dst0-tx:x_dst1-tx]
        else:
            shift=np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]])
            warped=cv2.warpPerspective(image,shift@self.transform,(x1-x0,y1-y0))
            mask=cv2.warpPerspective(np.full((h,w),255,np.uint8),shift@self.transform,(x1-x0,y1-y0),flags=cv2.INTER_NEAREST)
            target[mask>0]=warped[mask>0]
        s['canvas']=target;s['offset']=[x0,y0]
        return True

    def reset_preview(self):
        self.preview_cropped = True
        self.preview_bounds = None
        self.preview.fill(0)

    def render_preview(self):
        s = self.active
        canvas = s['canvas']
        origin = np.array(s['offset'])
        if self.preview_bounds is not None:
            bounds = np.clip(self.preview_bounds - origin, [0,0], canvas.shape[1::-1])
            (x0,y0),(x1,y1) = bounds
            if x0 >= x1 or y0 >= y1:
                return
            canvas = canvas[y0:y1, x0:x1]
            origin += bounds[0]
        image = canvas.copy()
        for m in s['markers']:
            x,y=np.rint(np.array(m['world'])-origin).astype(int)
            if not (0 <= x < image.shape[1] and 0 <= y < image.shape[0]):
                continue
            cv2.circle(image,(x,y),8,(0,255,0),-1)
            cv2.putText(image,m['text'][:40],(max(0,x-15),max(20,y-12)),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,0),2)
        scale=min(960/image.shape[1],240/image.shape[0])
        resized=cv2.resize(image,None,fx=scale,fy=scale)
        self.preview=np.zeros((240,960,3),np.uint8)
        self.preview[:resized.shape[0],:resized.shape[1]]=resized

    def save(self):
        manifest=[]
        for s in self.segments:
            image=s['canvas']
            if image is not None:
                name=f"segment-{s['id']:03d}.jpg"
                temp=self.directory/('temp-'+name)
                cv2.imwrite(str(temp),image,[cv2.IMWRITE_JPEG_QUALITY,92]);temp.replace(self.directory/name)
                s['size']=[image.shape[1],image.shape[0]]
            markers=[]
            for m in s['markers']:
                markers.append({**m,'pixel':[m['world'][0]-s['offset'][0],m['world'][1]-s['offset'][1]]})
            manifest.append(dict(id=s['id'],image=f"segment-{s['id']:03d}.jpg",size=s['size'],reason=s['reason'],markers=markers))
        data=dict(coordinate_system='approximate panorama pixels, NOT robot coordinates',segments=manifest)
        data['boundary_tracking'] = bool(self.tracker)
        data['inventory'] = (bracket_inventory(manifest,self.observed_books) if self.tracker
                             else inventory(manifest, self.observed_books, self.shelf_events))
        target = self.directory/'shelf-inventory.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(data['inventory'], ensure_ascii=False, indent=2))
        temporary.replace(target)
        (self.directory/'map.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
        payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
        html='''<!doctype html><meta charset="utf-8"><title>바코드 파노라마</title>
<style>body{font:16px sans-serif;background:#151a22;color:white;margin:24px} .viewport{overflow:auto;max-height:65vh;background:#080a0e;margin-bottom:24px}.map{position:relative}.map img{width:100%;display:block}.pin{position:absolute;transform:translate(-50%,-50%);border:2px solid white;background:#12a66a;color:white;cursor:pointer;border-radius:8px;padding:5px} #info{padding:14px;background:#263447;position:sticky;top:0;z-index:5} a{color:#91d7ff}</style>
<h1>이동 구간별 바코드 파노라마</h1><p>사진 위의 추정 위치입니다. 실제 로봇 좌표가 아닙니다. 연결이 끊긴 구간은 별도로 표시됩니다.</p><p>확대 <input id="zoom" type="range" min="50" max="300" value="100">%</p><div id="info">표시를 클릭하면 바코드 값과 촬영 사진을 볼 수 있습니다.</div><div id="maps"></div><script>
const data=PAYLOAD; const maps=document.getElementById('maps');
const list=document.createElement('section');maps.before(list);
for(const [id,books] of [...Object.entries(data.inventory.shelves),['서가 미확인',data.inventory.unassigned]]){
 const row=document.createElement('details');const heading=document.createElement('summary');
 heading.textContent=id+' · 도서 바코드 '+books.length+'개';row.append(heading);
 for(const b of books){const line=document.createElement('p');const a=document.createElement('a');a.href=b.photo;a.textContent=b.text;line.append(a);row.append(line)}list.append(row)}
for(const s of data.segments){const h=document.createElement('h2');h.textContent='구간 '+s.id+' · '+s.markers.length+'개 위치';maps.append(h);const v=document.createElement('div');v.className='viewport';const m=document.createElement('div');m.className='map';m.style.width=s.size[0]+'px';m.dataset.width=s.size[0];const im=document.createElement('img');im.src=s.image;m.append(im);for(const r of s.markers){const p=document.createElement('button');p.className='pin';p.style.left=(r.pixel[0]/s.size[0]*100)+'%';p.style.top=(r.pixel[1]/s.size[1]*100)+'%';p.textContent=r.text;p.onclick=()=>{const info=document.getElementById('info');info.textContent=(r.shelf || '서가 미확인')+' | '+r.text+' | '+r.format+' | '+r.first_seen+' | ';const a=document.createElement('a');a.href=r.photo;a.target='_blank';a.textContent='원본 사진';info.append(a)};m.append(p)}v.append(m);maps.append(v)}document.getElementById('zoom').oninput=e=>document.querySelectorAll('.map').forEach(m=>m.style.width=(m.dataset.width*e.target.value/100)+'px');
</script>'''.replace('PAYLOAD',payload)
        (self.directory/'index.html').write_text(html)
        self.last_save=time.monotonic()
