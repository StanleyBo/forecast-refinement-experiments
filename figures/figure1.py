"""Observed merge, edited forecast cell, and the resulting planner decision."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parent
plt.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix",
                     "pdf.fonttype":42, "font.size":8.2})
ink, muted, accent = "#262625", "#585754", "#843F40"
fig=plt.figure(figsize=(7.04, 2.00))
for x, title in [(.012,"A   Measured merge"),(.409,"B   One forecast edit"),(.709,"C   Planner choice")]:
    fig.text(x,.957,title,fontsize=10.2,weight="bold",va="top",color=ink)

a=fig.add_axes([.064,.26,.305,.43])
with np.load(out/"figure1_case3.npz") as data:
    for key, label, style, color in [("ego","Ego","-",ink),("base","Base","--",muted),
                                    ("aux","Aux","-.",accent)]:
        xy=data[key]
        a.plot(xy[:,0],xy[:,1],style,color=color,label=label,lw=1.05)
        if key in ("ego","aux"):
            a.annotate("", xy=xy[-1], xytext=xy[-5], arrowprops={
                "arrowstyle":"-|>", "color":color, "lw":.85,
                "mutation_scale":6.2, "shrinkA":0, "shrinkB":0})
    xy=data["aux"][19:37]
    a.plot(xy[:,0],xy[:,1],color=accent,lw=2.7,label="Inserted",solid_capstyle="butt")
a.set(xlim=(-13,28), ylim=(-7,8), xticks=[-10,0,10,20], yticks=[-5,0,5], aspect="equal")
a.set_xlabel("x (m)",labelpad=1)
a.set_ylabel("y (m)",labelpad=1)
a.spines[["top","right"]].set_visible(False)
for s in ["bottom","left"]:
    a.spines[s].set_color(muted)
    a.spines[s].set_linewidth(.55)
a.tick_params(length=2.5, width=.55, labelsize=7.6,pad=1.8)
handles,labels=a.get_legend_handles_labels()
fig.legend(handles,labels,loc="upper left",bbox_to_anchor=(.021,.817),ncol=4,
           frameon=False,fontsize=7.3,handlelength=1.32,columnspacing=.72,handletextpad=.34,borderaxespad=0)

def table_axes(left,width):
    ax=fig.add_axes([left,.055,width,.75])
    ax.set(xlim=(0,1),ylim=(0,1))
    ax.axis("off")
    for y in [.77,.18]:
        ax.plot([0,1],[y,y],lw=.55,color=muted)
    return ax

b=table_axes(.409,.257)
cols=[.40,.64,.88]
for x, label in zip([.005]+cols,["Plan","Early","Middle","Late"]):
    b.text(x,.853,label,ha="left" if x<.1 else "center",color=muted)
for row,y in enumerate([.66,.475,.29]):
    b.text(.07,y,str(row+1),ha="center",va="center",fontsize=9.2)
    for col,x in enumerate(cols):
        if (row,col)==(0,1):
            b.text(x,y,"Edit",ha="center",va="center",weight="bold",color=accent,fontsize=9.3)
        else:
            b.plot([x-.033,x+.033],[y,y],lw=.75,color=muted)
b.text(0,.025,"Dash = original forecast",color=muted,fontsize=7.7)

c=table_axes(.709,.278)
for x,label,align in [(0,"Input","left"),(.55,"Plan","center"),(.99,"Ref. cost","right")]:
    c.text(x,.853,label,ha=align,color=muted)
for y,name,plan,cost,color in [(.62,"Base","2","102.596",ink),(.365,"Edited","1","100.147",accent)]:
    for x,val,align in [(0,name,"left"),(.55,plan,"center"),(.99,cost,"right")]:
        c.text(x,y,val,va="center",ha=align,color=color,fontsize=9.3)
c.text(0,.025,"Cost reduction",color=ink)
c.text(.99,.025,"2.449",weight="bold",ha="right",color=accent,fontsize=9.4)
fig.savefig(out/"figure1.pdf")
plt.close(fig)

