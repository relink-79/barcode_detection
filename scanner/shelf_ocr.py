from pathlib import Path
import subprocess
import cv2
from inventory import shelf_id

OCR = Path(__file__).resolve().parent/'ocr'

def printed_shelf(frame, box):
    x1,y1,x2,y2 = map(int,box)
    patch = frame[max(0,y1):y2,max(0,x1):x2]
    if not patch.size:
        return None
    if patch.shape[0] > patch.shape[1]:
        patch = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    for view in (patch, cv2.rotate(patch, cv2.ROTATE_180)):
        h,w = view.shape[:2]
        line = view[int(.72*h):int(.93*h),int(.075*w):int(.90*w)]
        if min(line.shape[:2])<4:
            continue
        line = cv2.resize(line,None,fx=4,fy=4,interpolation=cv2.INTER_CUBIC)
        try:
            run = subprocess.run([str(OCR/'tesseract'),'stdin','stdout','--tessdata-dir',str(OCR),'--psm','7','-c','tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ-'],input=cv2.imencode('.png',line)[1].tobytes(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=2)
        except (OSError,subprocess.TimeoutExpired):
            continue
        value=shelf_id(run.stdout.decode().strip().strip('-'))
        if value:
            return value
