#!/usr/bin/env python3
"""Render the v10 diagnostic trajectories and registered comparisons, offline."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plan_scf_v10 import SYSTEMS
from report_scf_v7 import unpack

TEXT, MUTED, GRID = '#132d42', '#53667a', '#dce5ec'
OLD, TUNED, SCREEN = '#788798', '#bd5415', '#007a73'
NAMES = ('Al108   900 K', 'Cu64   450 K', 'Al32   300 K')
mpl.rcParams.update({'font.family':'sans-serif',
                     'font.sans-serif':['Noto Sans CJK JP','IPAPGothic','DejaVu Sans'],
                     'font.size':12, 'text.color':TEXT, 'axes.labelcolor':MUTED,
                     'xtick.color':MUTED,'ytick.color':MUTED, 'axes.edgecolor':GRID,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'mathtext.default':'regular','axes.axisbelow':True,
                     'axes.titleweight':'bold','axes.titlepad':14})


def histories(root):
    controls=json.loads((root/'controls.json').read_text())
    fig, axes=plt.subplots(1,3,figsize=(13.4,5.4),sharey=True)
    fig.subplots_adjust(left=.071,right=.98,top=.772,bottom=.22,wspace=.13)
    colors=(OLD,TUNED,SCREEN)
    for ax,sys,title in zip(axes,SYSTEMS,NAMES):
        d=unpack(root/'sessions'/('Hist-'+sys+'.json.gz'))
        chosen=controls[sys]['label']
        if not chosen.startswith('A'):
            raise ValueError('expected a history-only tuned control')
        ax.set_title(title,loc='left',fontsize=15)
        ax.set_yscale('log')
        ax.set(xlim=(0,60),ylim=(5.e-13,4),xticks=[0,10,20,30,40,50,60])
        ax.set_yticks([10.**-n for n in range(0,13,2)])
        ax.grid(axis='y',linewidth=.85,color=GRID)
        ax.tick_params(length=0,pad=7)
        ax.axhline(1.e-6,color=TEXT,ls=(0,(4,4)),lw=1.2)
        for i,key in enumerate(('A7',chosen,'NS7')):
            job='diag-'+key
            y=[float(row['NormRD']) or math.nan for row in d['timelines'][job]]
            x=range(1,len(y)+1)
            ax.plot(x,y,color=colors[i],lw=1.8,marker='.',ms=3.4)
            n,=[r['N6'] for r in d['rows'] if r['job']==job]
            if n is not None:
                ax.plot(n,y[n-1],marker='o',ms=6.8,mec='white',mew=1.1,color=colors[i],zorder=4)
            ax.text(.01+.34*i,-.23,key+'   '+('—' if n is None else str(n)+'回'),
                    color=colors[i],transform=ax.transAxes,weight='bold',size=12)
    axes[0].set_ylabel('密度残差  NormRD',labelpad=7)
    fig.text(.07,.934,'残差が $10^{-6}$ に初めて達した反復',weight='bold',fontsize=17,va='center')
    fig.legend([Line2D([0],[0],color=c,lw=3) for c in colors],
               ['通常幅・履歴7','調整済み通常幅','遮蔽のみ・履歴7'],loc='center right',
               bbox_to_anchor=(.99,.932),frameon=False,ncol=3,columnspacing=1.25,handlelength=1.7)
    fig.text(.07,.027,'横軸は SCF 反復番号。各点は混合精度の診断実行から取得し、印字がゼロの点は省略。',color=MUTED,size=11)
    fig.savefig(root/'residuals.png',dpi=164)
    plt.close(fig)


def changes(root):
    path=root/'prospective.csv'
    if not path.is_file():
        return
    with path.open() as stream:
        rows=list(csv.DictReader(stream))
    if len(rows)!=29:
        return
    main, panel=rows[:13],rows[13:]
    if any(r['group']!='panel' for r in panel):
        raise ValueError('prospective inputs out of order')
    names=('Cu108','Cu32','Al64','Al16','Mg96','Na54','Cu27','Al108  450 K',
           'Al107 空孔','Al108 変位','Ge64','MgO64','Al(111) 薄膜')
    fig,axes=plt.subplots(1,2,figsize=(11.8,7.5),gridspec_kw={'width_ratios':[1.1,1]})
    fig.subplots_adjust(left=.149,right=.973,bottom=.15,top=.775,wspace=.43)
    fig.text(.043,.929,'自動選択で $10^{-6}$ 到達までの反復は何回変わったか',size=18,weight='bold')
    fig.text(.043,.866,'新規則 − 通常幅。負なら反復が減り、+3 以上なら悪化の上限を超える。',size=12,color=MUTED)
    ax=axes[0]
    ax.set_title('未使用の入力  13件',loc='left',size=14)
    diffs=[int(r['change']) for r in main if r['change']]
    ax.set(ylim=(12.7,-.7),xlim=(min([-3,*diffs])-2.3,max([3,*diffs])+1.8))
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=8,integer=True))
    ax.set_yticks(range(len(main)),names)
    ax.axvline(0,color=TEXT,lw=1)
    ax.axvline(2.5,color=TUNED,ls='--',lw=1)
    ax.grid(axis='x',color=GRID,lw=.7)
    for i,r in enumerate(main):
        if not r['change']:
            ax.text(0,i,'未到達',va='center',color=MUTED,backgroundcolor='white')
            continue
        d=int(r['change'])
        c=SCREEN if d<0 else TUNED if d>0 else MUTED
        ax.hlines(i,0,d,color=c,lw=2.2)
        ax.plot(d,i,'o',color=c,ms=7)
        ax.annotate(format(d,'+d') if d else '0',(d,i),xytext=(-8 if d<0 else 8,0),
                    textcoords='offset points',ha='right' if d<0 else 'left',va='center',color=c,weight='bold')
    for y in (6.5,9.5,11.5):
        ax.axhline(y,color=GRID,ls='--')
    ax.tick_params(length=0,pad=7)
    ax.spines['left'].set_visible(False)
    ax=axes[1]
    ax.set_title('温度と k 点を変えた検証  16件',loc='left',size=14)
    data={r['system']:r for r in panel}
    ax.set(xlim=(0,4),ylim=(4,0))
    ax.set_xticks([.5,1.5,2.5,3.5],[str(t)+' K' for t in (300,450,600,900)])
    ax.set_yticks([.5,1.5,2.5,3.5],['Al32  $2^3$','Al32  $3^3$','Cu32  $2^3$','Cu32  $3^3$'])
    for j,(element,k) in enumerate([('Al',2),('Al',3),('Cu',2),('Cu',3)]):
        for i,temp in enumerate((300,450,600,900)):
            row=data[f'{element}32k{k}T{temp}']
            d=int(row['change']) if row['change'] else None
            c=SCREEN if d and d<0 else TUNED if d and d>0 else MUTED
            label='未到達' if d is None else format(d,'+d') if d else '0'
            ax.add_patch(plt.Rectangle((i+.02,j+.02),.96,.96,color=c,alpha=.08+min(abs(d or 0)*.04,.20),ec='none'))
            ax.text(i+.5,j+.5,label,color=c,ha='center',va='center',weight='bold',size=13)
    ax.tick_params(length=0,pad=7)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.047,.036,'左の上から金属7件、Al108の変種3件、対照2件、薄膜1件。Na54はCPU対角化。右の16件は符号検定に含めない。',color=MUTED,size=10.5)
    fig.savefig(root/'rule.png',dpi=164)
    plt.close(fig)


def spin_residuals(root):
    """The diagnostic horizon is the same, including for non-arrivals."""
    with (root/'iron-norms.csv').open() as f:
        samples=list(csv.DictReader(f))
    with (root/'iron.csv').open() as f:
        probes={r['label']:r for r in csv.DictReader(f) if r['session']=='Iron-D'}
    panels=[('A1','通常幅・毎回'),('A2','通常幅・隔回'),
            ('NS','電荷遮蔽のみ'),('K2S','分離幅＋電荷遮蔽')]
    fig,axes=plt.subplots(1,len(panels),figsize=(14.4,5.3),sharey=True)
    fig.subplots_adjust(left=.07,right=.98,bottom=.21,top=.75,wspace=.12)
    for ax,(key,label) in zip(axes,panels):
        series=[r for r in samples if r['label']==key]
        x=[int(r['step']) for r in series]
        if x!=list(range(5,61)):
            raise ValueError(f'{key}: incomplete Fe64 trace')
        n=probes[key]['N6']
        ax.set_title(f'{key}   {label}',loc='left',fontsize=14)
        ax.set_yscale('log')
        ax.set(xlim=(4,61),ylim=(1.e-10,15),xticks=[5,20,40,60])
        ax.set_yticks([10.**i for i in range(-10,1,2)])
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='y',color=GRID,lw=.8)
        ax.axhline(1.e-6,color=TEXT,ls=(0,(4,3)),lw=1.2)
        for field,color in [('charge',TUNED),('magnetic',SCREEN)]:
            ax.plot(x,[float(r[field]) or math.nan for r in series],color=color,lw=1.9)
        note=(f'全残差は {n} 回目に到達' if n else '全残差は 60 回で未到達')
        ax.text(.01,-.19,note,transform=ax.transAxes,weight='bold',size=11.5)
    axes[0].set_ylabel('Kerker 重み付きの残差',labelpad=8)
    fig.text(.07,.93,'Fe64   電荷と磁化の収束過程',weight='bold',size=18,va='center')
    fig.legend([Line2D([],[],color=TUNED,lw=3),Line2D([],[],color=SCREEN,lw=3),
                Line2D([],[],color=TEXT,ls='--',lw=1.5)],
               ['電荷成分','磁化成分','到達の基準  $10^{-6}$'],loc='center right',
               bbox_to_anchor=(.98,.93),frameon=False,ncol=3,columnspacing=1.6,handlelength=2.1)
    fig.text(.07,.033,'横軸は SCF 反復番号。600 K、履歴12、全区間 FP64 の診断。全残差は2成分の二乗和の平方根。',size=11,color=MUTED)
    fig.savefig(root/'iron.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    root=parser.parse_args().root
    histories(root)
    changes(root)
    if (root/'iron-norms.csv').is_file():
        spin_residuals(root)
