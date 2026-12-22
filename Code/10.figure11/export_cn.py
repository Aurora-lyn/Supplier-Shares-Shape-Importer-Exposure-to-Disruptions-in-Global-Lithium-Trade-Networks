from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent/'tables'
s=pd.read_csv(p/'primary.csv')
s['stage']=s.stage.map(dict(upstream='上游',midstream='中游',downstream='下游'))
s['metric']=s.metric.map(dict(reach='平均波及的其他经济体数（个）',global_pct='平均全球进口缺口率（%）',local_pct='买方最高进口缺口率的平均值（%）'))
s['position']=s.position.map(dict(above='高于上限',inside='区间内',below='低于下限'))
cn={'stage':'环节','year':'年份','metric':'比较指标','n_origins':'起点数','n_draws':'对照网络数','observed':'真实网络模拟均值','null_mean':'随机网络均值','q025':'随机区间下限','q975':'随机区间上限','position':'真实值位置','difference':'差值（个或百分点）','ratio':'真实值与对照均值之比','mc_two_sided':'双侧模拟尾部概率','holm36':'Holm校正后（36项）'}
s[list(cn)].rename(columns=cn).to_csv(p/'主对照_中文.csv',index=False,encoding='utf-8-sig',float_format='%.8g')
