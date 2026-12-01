from figure_style import *
from matplotlib.patches import FancyBboxPatch,Ellipse,Rectangle,FancyArrowPatch,Polygon
from matplotlib.lines import Line2D
BLUE='#153c5c';LINE='#64748b';Alpha='#f97316';GREEN='#238b45'
def canvas(w,h):
 fig,ax=plt.subplots(figsize=(w/25.4,h/25.4));fig.subplots_adjust(0,0,1,1);ax.set_xlim(0,w);ax.set_ylim(h,0);ax.axis('off');return fig,ax

def box(ax,x,y,w,h,text,fc='#eff6fb',ec=BLUE,bold=False):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1.3',facecolor=fc,edgecolor=ec,linewidth=.65);ax.add_patch(p);t=ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontweight='bold' if bold else 'normal',color='white' if fc==BLUE else BLUE,linespacing=1.05);t._containing_box=(x,y,w,h);return p

def wrap_box_text(ax,text,width,bold=False,italic=False):
 renderer=ax.figure.canvas.get_renderer();font=font_manager.FontProperties(family='Times New Roman',size=FONT,weight='bold' if bold else 'normal',style='italic' if italic else 'normal')
 max_width=abs(ax.transData.transform((width,0))[0]-ax.transData.transform((0,0))[0]);lines=[];line=''
 for word in text.replace('\n',' ').split():
  candidate=(line+' '+word).strip()
  if line and renderer.get_text_width_height_descent(candidate,font,False)[0]>max_width:lines.append(line);line=word
  else:line=candidate
 if line:lines.append(line)
 return '\n'.join(lines)

def path(ax,points,color=LINE,dashed=False,arrow=False):
 x,y=zip(*points);ax.plot(x,y,color=color,lw=.65,ls='--' if dashed else '-',zorder=0)
 if arrow:ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops={'arrowstyle':'-|>','color':color,'lw':.65,'mutation_scale':6},zorder=0)
def paragraph(ax,x,y,title,text,question,w,h,fc,ec):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=2',facecolor=fc,edgecolor='none'));texts=[ax.text(x+3,y+3,title,ha='left',va='top',fontweight='bold',color=ec),ax.text(x+3,y+9,wrap_box_text(ax,text,w-6),ha='left',va='top',linespacing=1.05,color='#17334f')]
 if question:texts.append(ax.text(x+3,y+h-3,wrap_box_text(ax,question,w-6,True,True),ha='left',va='bottom',fontstyle='italic',fontweight='bold',color=ec,linespacing=1.05))
 for t in texts:t._containing_box=(x,y,w,h)

def audit_boxes(fig):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();bad=[]
 for ax in fig.axes:
  for t in ax.texts:
   if not hasattr(t,'_containing_box') or not t.get_text():continue
   x,y,w,h=t._containing_box;a=ax.transData.transform((x,y));b=ax.transData.transform((x+w,y+h));r=t.get_window_extent(renderer)
   if r.x0<min(a[0],b[0])+1 or r.x1>max(a[0],b[0])-1 or r.y0<min(a[1],b[1])+1 or r.y1>max(a[1],b[1])-1:bad.append(t.get_text())
 if bad:raise ValueError('Text does not fit its containing box: '+repr(bad))
def icon(ax,name,x,y):
 if name=='Wind':
  ax.plot([x,x],[y-4,y+5],color=BLUE,lw=1)
  for a in [90,210,330]:
   t=np.deg2rad(a);ax.plot([x,x+4*np.cos(t)],[y-3,y-3+4*np.sin(t)],color=BLUE,lw=1.2)
 elif name=='Solar':
  ax.add_patch(Polygon([[x-4,y-3],[x+4,y-3],[x+2,y+2],[x-6,y+2]],fill=False,edgecolor=BLUE,lw=1))
  for k in [-2,1]:ax.plot([x+k,x+k-2],[y-3,y+2],color=BLUE,lw=.6)
  ax.plot([x-5,x+3],[y-.5,y-.5],color=BLUE,lw=.6)
 elif name=='Hydro':
  ax.add_patch(Rectangle((x-4,y-3),8,6,fill=False,edgecolor=BLUE,lw=1));ax.plot([x-4,x-2,x,x+2,x+4],[y+3,y+2,y+3,y+2,y+3],color=BLUE,lw=1)
 elif name=='Thermal':
  ax.add_patch(Rectangle((x-4,y-1),8,4,facecolor=BLUE));ax.add_patch(Rectangle((x-3,y-5),2,5,facecolor=BLUE));ax.add_patch(Rectangle((x+1,y-3),2,3,facecolor=BLUE));ax.plot([x-2,x-1,x+1],[y-7,y-8,y-8],color=BLUE,lw=2)
 else:
  ax.add_patch(Rectangle((x-3,y-5),6,10,fill=False,edgecolor=BLUE,lw=1));ax.add_patch(Rectangle((x-1,y-6),2,1,facecolor=BLUE));ax.add_patch(Polygon([[x,y-3],[x-1.5,y+.5],[x+.5,y],[x,y+3],[x+2,y-1],[x,y-1]],facecolor=BLUE))

fig,ax=canvas(160,197)
paragraph(ax,2,3,'Generators','Generate electricity from a range\nof sources (e.g. wind, solar, hydro,\nthermal) and submit bids into\nthe market.','How can we make profit on\nour energy investments?',48,45,'#deecf6','#153c5c')
paragraph(ax,54,3,'Regulators','Set the rules, ensure market\nintegrity and oversee the reliable,\nsecure and efficient operation\nof the market.','',49,31,'#e0ecdc','#245c3b')
paragraph(ax,107,3,'Retailers','Purchase electricity from the\nwholesale market and sell to end\nusers, often bundling with network\nand retail services.','I want a competitive electricity\nprice to supply my customers.',51,45,'#fff0cc','#925f05')
ax.text(64,44,'AER',ha='center',fontweight='bold');ax.text(64,49,'Australian\nEnergy Regulator',ha='center',va='top',linespacing=1.05);ax.text(92,44,'AEMC',ha='center',fontweight='bold');ax.text(92,49,'Australian\nEnergy Market\nCommission',ha='center',va='top',linespacing=1.05);path(ax,[(78,34),(78,65),(78,85)],'#245c3b',True,True)
for name,y in [('Wind',69),('Solar',85),('Hydro',101),('Thermal',117),('Battery',133)]:
 icon(ax,name,8,y);ax.text(17,y-2,name,fontweight='bold',va='center');ax.text(17,y+2,'Scheduled /\nsemi-scheduled\ngenerator' if name=='Battery' else 'Generator',va='top',linespacing=1.0);path(ax,[(39,y),(49,y),(62,96 if y<101 else 104)],BLUE,False,True)
ax.add_patch(Ellipse((79,100),35,20,facecolor='#245c3b',edgecolor='none'));ax.text(79,97,'AEMO',color='white',ha='center',va='center',fontweight='bold');ax.text(79,102,'Australian Energy\nMarket Operator',color='white',ha='center',va='center',linespacing=1.05)
paragraph(ax,110,54,'Consumers','Households and businesses\npurchase electricity from\nretailers for their own use.','I want a reliable electricity\nsupply at a fair price.',48,37,'#deecf6',BLUE)
for i,y in enumerate([103,119,135]):
 box(ax,105,y-4,23,8,f'Retailer {"ABC"[i]}',fc='#fff6df',ec='#925f05');path(ax,[(96,100),(101,y),(105,y)],'#925f05',False,True);path(ax,[(128,y),(132,y),(132,116)],'#925f05')
box(ax,137,105,22,12,'Residential',fc='#eef5fa');box(ax,137,124,22,16,'Commercial\n& industrial',fc='#eef5fa');path(ax,[(132,116),(134,116),(137,111)],'#925f05',False,True);path(ax,[(132,116),(134,116),(137,132)],'#925f05',False,True)
path(ax,[(79,110),(79,149)],'#245c3b',True,True)
box(ax,3,149,100,45,'',fc='white',ec='#94a3b8');ax.text(53,153,'National Electricity Market (NEM)',ha='center',va='top',fontweight='bold');ax.text(53,158,'Real-time balance of supply and demand',ha='center',va='top');box(ax,8,165,35,14,'Supply\nGeneration offers\n(bids)',fc='#deecf6',ec='none');box(ax,63,165,35,14,'Demand\nConsumer demand\n(bids)',fc='#ffead8',ec='none');ax.text(53,171,'=',ha='center',va='center');ax.text(53,182,'Prices are determined through central dispatch based on\nthe lowest-cost combination of generation to meet demand\nin real time.',ha='center',va='top',linespacing=1.05)
paragraph(ax,108,149,'Market outcome','A cleared price is set for each\n5-minute interval, reflecting the\nbalance of supply and demand.','How can we set a long-term\nprice that is viable to meet\nour obligations?',50,45,'#fbd6b9','#9b3712');path(ax,[(103,174),(108,174)],'#9b3712',False,True)
audit_boxes(fig);save(1,fig)

fig,ax=canvas(77,217);ax.set_ylim(229,0);box(ax,12,3,59,15,'Electricity Price\nForecasting (EPF)',bold=True);path(ax,[(12,10),(2,10),(2,155)],BLUE)
categories=[(33,'Model Inputs',[(27,'Feature Generation\nand Selection'),(42,'Forecasts as Inputs')]),(67,'Pre-processing',[(60,'Spike Processing'),(75,'Seasonal Trend\nDecomposition')]),(104,'Models',[(91,'Hybrid Approach'),(105,'Statistical Approach'),(119,'Machine Learning\nApproach')])]
for y,label,children in categories:
 box(ax,7,y-6,25,12,label,fc='#feeddc',ec=Alpha,bold=True);path(ax,[(2,y),(7,y)],BLUE,False,True)
 for cy,text in children:box(ax,38,cy-6,37,12,text,fc='#feeddc',ec=Alpha,bold=True);path(ax,[(32,y),(35,y),(35,cy),(38,cy)],BLUE,False,True)
for y,text in [(140,'Hyperparameter Tuning'),(155,'Evaluation Techniques')]:box(ax,7,y-6,68,12,text,fc='#feeddc',ec=Alpha,bold=True);path(ax,[(2,y),(7,y)],BLUE,False,True)
box(ax,22,172,34,11,'Applications',fc='#e6f4e7',ec=GREEN,bold=True)
leaves=[(3,191,'Result\nInterpretability'),(41,191,'Spike\nPrediction'),(3,207,'Point\nForecasting'),(41,207,'Probabilistic\nForecasting'),(22,222,'Risk Management')]
for x,y,text in leaves:
 box(ax,x,y-6,33,12,text,fc='#e6f4e7',ec=GREEN,bold=True)

 if x<22:path(ax,[(39,183),(39,y),(x+33,y)],BLUE,False,True)
 elif x>22:path(ax,[(39,183),(39,y),(x,y)],BLUE,False,True)
 else:path(ax,[(39,183),(39,y-6)],BLUE,False,True)
audit_boxes(fig);save(2,fig)

fig,ax=canvas(77,211)
for x,y,w,text in [(13,4,42,'Queensland\n(QLD)'),(13,48,42,'New South Wales\n(NSW)'),(8,95,31,'Victoria\n(VIC)'),(3,159,31,'Tasmania\n(TAS)'),(43,159,31,'South Australia\n(SA)')]:box(ax,x,y,w,13,text,fc=BLUE,bold=True)
for x,y,w,text in [(2,25,32,'QNI\nNSW1-QLD1'),(40,25,35,'Terranora\nN-Q-MNSP1'),(8,72,31,'VIC1-NSW1'),(2,132,32,'Basslink\nT-V-MNSP1'),(43,119,31,'Heywood\nV-SA'),(43,138,31,'Murraylink\nV-S-MNSP1'),(43,78,31,'EnergyConnect\nNSW1-SA1')]:box(ax,x,y,w,12,text,fc='#f4f8fc',ec='#94a3b8')
for pts in [[(22,17),(18,17),(18,25)],[(45,17),(57.5,17),(57.5,25)],[(18,37),(18,48)],[(57.5,37),(57.5,44),(45,44),(45,48)],[(24,61),(24,72)],[(24,84),(24,95)],[(18,108),(18,132)],[(18,144),(18,159)],[(39,101),(59,101),(59,119)],[(39,105),(40,105),(40,144),(43,144)],[(59,131),(59,159)],[(59,150),(65,150),(65,159)]]:path(ax,pts)
path(ax,[(55,54),(76,54),(76,84),(74,84)],dashed=True);path(ax,[(74,84),(76,84),(76,165),(74,165)],dashed=True)
box(ax,4,182,9,5,'',fc=BLUE);ax.text(16,184.5,'State (NEM region)',va='center');box(ax,4,191,9,5,'',fc='white',ec='#94a3b8');ax.text(16,193.5,'Interconnector (name and IDs)',va='center');path(ax,[(4,203),(14,203)]);ax.text(17,203,'Synchronous link',va='center');path(ax,[(4,209),(14,209)],dashed=True);ax.text(17,209,'Non-synchronous link (DC)',va='center')
save(3,fig)

fig,ax=figure(3.5);fig.subplots_adjust(left=.22,right=.96,bottom=.20,top=.85);x=np.linspace(-2000,2000,1001);ax.axvspan(-100,100,color='#e8f2fc');ax.axhline(0,color='#d8dee4',lw=.5);ax.axvline(0,color='#d8dee4',lw=.5);ax.plot(x,np.arcsinh(x/100),color='#3498db');ax.plot([1000],[np.arcsinh(10)],'o',color='#3498db');ax.set(xlim=(-2000,2000),ylim=(-4,4),xlabel='Original price ($/MWh)',ylabel='Transformed price (unitless)');ax.set_xticks([-2000,-1000,0,1000,2000],['-2,000','-1,000','0','1,000','2,000'],rotation=45,ha='right');ax.set_yticks([-4,-2,0,2,4]);ax.text(.04,.95,'arcsinh(price / 100)',transform=ax.transAxes,va='top');heading(fig,'Arcsinh price transformation');save(4,fig)

fig,ax=figure(3.5);fig.subplots_adjust(left=.19,right=.97,bottom=.21,top=.77);x=np.linspace(0,3,301);ax.plot(x,x,color='#3498db',label='MAE: |error|');ax.plot(x,x*x,color='#e67e22',label='L2 training loss: error squared');ax.set(xlim=(0,3),ylim=(0,9),xlabel='Absolute error in transformed space',ylabel='Loss contribution');heading(fig,'Absolute and squared error in transformed space');legend(fig,ax,.89,1);save(5,fig)
