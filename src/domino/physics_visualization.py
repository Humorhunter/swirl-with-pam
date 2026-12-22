"""Render-aware audit overlays, with raw-state / RGB alignment explicitly unresolved."""
import base64
import io
import numpy as np
from PIL import Image, ImageDraw


def project_render_square(point, fx, center, width, height):
    # USD camera horizontal aperture, square render pixels; 1920x1080 video padded
    # to 1920x1920. Captured camera JSON fy disagrees with this render aspect ratio.
    x,y,z=point
    return np.array([center[0]*width+fx*x/-z*width,
                     height/2-fx*y/-z*height])


def overlay(root,row,s,frame):
    image_path=root/row['input']['baseline_images'][int(frame==row['frame_to'])]
    with Image.open(image_path) as source:
        im=source.convert('RGB');im.thumbnail((640,480))
    draw=ImageDraw.Draw(im);width,height=im.size
    if s is None:
        draw.text((5,5),'State validation failed; ID overlay unavailable',fill='yellow')
    else:
        camera=s['camera']['camera']
        for m in s['mapping']:
            if m['object_type'] not in ('domino','ball'):continue
            i=m['array_index'];pts=[]
            for f in range(row['frame_from'],frame+1):
                p=s['p'][i,f]
                if p[2]<0:
                    pts.append(tuple(project_render_square(p,camera['focal_length'][f][0],camera['principal_point'][f],width,height)))
            if not pts:continue
            color='#ffff00' if m['object_type']=='ball' else '#ff55bb'
            if len(pts)>1:draw.line(pts,fill=color,width=2)
            x,y=pts[-1]
            if 0<=x<width and 0<=y<height:
                draw.ellipse((x-2,y-2,x+2,y+2),fill=color)
                label='raw_ball' if m['object_type']=='ball' else m['semantic_object_id'].replace('domino_','D')
                draw.text((x+3,y-7),label,fill=color,stroke_width=1,stroke_fill='black')
        draw.text((5,5),'RAW STATE projection; RGB time alignment UNVERIFIED',fill='yellow')
    buffer=io.BytesIO();im.save(buffer,format='JPEG',quality=85)
    return 'data:image/jpeg;base64,'+base64.b64encode(buffer.getvalue()).decode()
