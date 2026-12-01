from pathlib import Path
import re,subprocess,tempfile,xml.etree.ElementTree as ET
import numpy as np
ROOT=Path(__file__).resolve().parents[1];DATA=ROOT/'data'
def numbers(s):return [float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?',s)]
def extract(svg):
 root=ET.parse(svg).getroot();rectangles=[];out={}
 for e in root:
  if e.tag.endswith('path') and e.get('fill','').startswith('rgb(100%'):
   pts=np.array(numbers(e.get('d',''))).reshape(-1,2);x0,y0=pts.min(0);x1,y1=pts.max(0)
   if 40<y1-y0<80:rectangles.append((x0,y0,x1,y1))
 lines=[e for e in root if e.tag.endswith('path') and e.get('fill')=='none' and e.get('stroke-opacity')=='0.9'];assert len(lines)==len(rectangles)==9
 for i,(rect,line) in enumerate(zip(rectangles,lines)):
  points=np.array(numbers(line.get('d'))).reshape(-1,2);a,b,c,d,e,f=numbers(line.get('transform'));xx=a*points[:,0]+c*points[:,1]+e;yy=b*points[:,0]+d*points[:,1]+f;x0,y0,x1,y1=rect;out[f'line_{i}']=np.column_stack(((xx-x0)/(x1-x0),(y1-yy)/(y1-y0)));out[f'codes_{i}']=np.array([1 if k=='M' else 2 for k in re.findall('[ML]',line.get('d'))],dtype='u1');out[f'color_{i}']=np.array(numbers(line.get('stroke')))/100
 for panel,prefix in [(3,'rgb(83.528'),(4,'rgb(0%, 61.959')]:
  pts=[]
  for node in root:
   if node.tag.endswith('path') and node.get('fill','').startswith(prefix):
    v=numbers(node.get('transform',''))
    if len(v)==6:pts.append(v[-2:])
  pts=np.asarray(pts);x0,y0,x1,y1=rectangles[panel];out[f'scatter_{panel}']=np.column_stack(((pts[:,0]-x0)/(x1-x0),(y1-pts[:,1])/(y1-y0)))
 x0,y0,x1,y1=rectangles[-1];a,b,c,d,e,f=numbers(lines[-1].get('transform'));out['year_tick_positions']=(np.array([32.876245,117.137698,201.629801,285.887344,370.148797,454.406340])*a+e-x0)/(x1-x0)
 np.savez_compressed(DATA/'target_vector_data.npz',**out)
if __name__=='__main__':
 with tempfile.TemporaryDirectory() as temp:
  svg=Path(temp)/'target.svg';subprocess.run(['pdftocairo','-svg',str(DATA/'original_sources/target_derivation_overview.pdf'),str(svg)],check=True);extract(svg)
