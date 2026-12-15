# Extra checks for the rainfall presentation: police weather/surface vs fatal (A1) share, 2018-2025.
import json
from scipy.stats import chi2_contingency
import statsmodels.api as sm
# Run from the repository root:  python rainfall_presentation/rainfall_extra_checks.py
# Needs pandas, numpy, scipy, statsmodels. Reads data/raw/<year>/accidents_<year>.zip.
import zipfile, io, sys, pandas as pd, numpy as np
from pathlib import Path
RAW=Path("data/raw")
KEEP=["發生日期","發生時間","事故類別名稱","發生地點","天候名稱","光線名稱","道路類別-第1當事者-名稱",
 "速限-第1當事者","道路型態大類別名稱","事故位置大類別名稱","路面狀況-路面狀態名稱","事故類型及型態大類別名稱",
 "事故類型及型態子類別名稱","肇因研判大類別名稱-主要","肇因研判子類別名稱-主要","死亡受傷人數","經度","緯度","處理單位名稱警局層"]
frames=[]
for y in range(2018,2026):
    z=zipfile.ZipFile(RAW/str(y)/f"accidents_{y}.zip")
    for n in z.namelist():
        if not n.lower().endswith(".csv"): continue
        b=z.read(n)
        for enc in ("utf-8-sig","cp950"):
            try: df=pd.read_csv(io.BytesIO(b),dtype=str,encoding=enc,usecols=lambda c: c in KEEP); break
            except UnicodeDecodeError: pass
        if "發生時間" not in df.columns: continue
        df=df.drop_duplicates(); df["year"]=y
        frames.append(df)
    print(y, sum(len(f) for f in frames), flush=True)
acc=pd.concat(frames,ignore_index=True)
acc=acc[acc["事故類別名稱"].isin(["A1","A2"])]
acc.to_pickle("acc.pkl")
print(acc.shape); print(pd.crosstab(acc.year,acc["事故類別名稱"],margins=True))

# ---- statistics ----
from scipy.stats import chi2_contingency, norm
import statsmodels.api as sm
a=acc.copy()
out={}
a["fatal"]=(a["事故類別名稱"]=="A1").astype(int)
t=a["發生時間"].astype(str)
hh=np.where(t.str.contains("時"), t.str.extract(r"(\d+)時")[0], t.str.replace(r"\D","",regex=True).str.zfill(6).str[:2])
a["hour"]=pd.to_numeric(pd.Series(hh,index=a.index),errors="coerce")
print(a.hour.value_counts(dropna=False).sort_index().head(3), a.hour.isna().sum())
w=a["天候名稱"]; a["wx"]=np.select([w=="晴",w=="陰",w.isin(["雨","暴雨"])],["clear","cloudy","rain"],"other")
s=a["路面狀況-路面狀態名稱"]; a["surf"]=np.select([s=="乾燥",s=="濕潤"],["dry","wet"],"other")
L=a["光線名稱"]; a["light"]=np.select([L=="日間自然光線",L=="晨或暮光",L.str.contains("無照明")&L.str.contains("夜間"),L.str.contains("夜間")],["day","dawn_dusk","night_unlit","night_lit"],"other_lit")
a["light"]=np.where(L.isin(["有照明且開啟","有照明未開啟或故障","無照明"]),"other_lit",a["light"])
ct=a["事故類型及型態大類別名稱"]; a["ctype"]=np.select([ct=="車與車",ct.isin(["人與汽(機)車","人與車"]),ct.isin(["汽(機)車本身","車輛本身"])],["vehicle_vehicle","pedestrian","single_vehicle"],"other")
a["hb"]=pd.cut(a.hour,[-1,5,9,15,19,23],labels=["00-05","06-09","10-15","16-19","20-23"]).astype(str)
rc=a["道路類別-第1當事者-名稱"].fillna("NA"); top=rc.value_counts().index[:6]; a["road"]=np.where(rc.isin(top),rc,"other")
# 1. weather table
def tab(col):
    g=a.groupby(col)["fatal"].agg(["sum","count"]); g["per1000"]=g["sum"]/g["count"]*1000
    z=1.96; p=g["sum"]/g["count"]; n=g["count"]
    c=(p+z*z/(2*n))/(1+z*z/n); h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    g["lo"]=(c-h)*1000; g["hi"]=(c+h)*1000; return g
for col in ["wx","surf"]:
    g=tab(col); print(g); out[col]=g.round(4).reset_index().to_dict("records")
    chi=chi2_contingency(pd.crosstab(a[col],a.fatal)); out[col+"_chi2"]=[chi[0],chi[2],chi[1]]; print(chi[:3])
# 2. rain vs clear: RR, bootstrap, permutation
rng=np.random.default_rng(2026)
def compare(mask1,mask0,name):
    x1,n1=a.loc[mask1,"fatal"].sum(),mask1.sum(); x0,n0=a.loc[mask0,"fatal"].sum(),mask0.sum()
    p1,p0=x1/n1,x0/n0; B=20000
    b1=rng.binomial(n1,p1,B)/n1; b0=rng.binomial(n0,p0,B)/n0
    rr=b1/b0; rd=(b1-b0)*1000
    # permutation: under H0 labels exchangeable -> A1 count in group1 ~ hypergeometric
    K=x1+x0; perm=rng.hypergeometric(K,n1+n0-K,n1,200000)
    obs=p1-p0; d=perm/n1-(K-perm)/n0
    pperm=(np.sum(np.abs(d)>=abs(obs))+1)/(len(d)+1)
    r=dict(x1=int(x1),n1=int(n1),x0=int(x0),n0=int(n0),p1k=p1*1000,p0k=p0*1000,RR=p1/p0,RR_lo=np.percentile(rr,2.5),RR_hi=np.percentile(rr,97.5),
           RD=(p1-p0)*1000,RD_lo=np.percentile(rd,2.5),RD_hi=np.percentile(rd,97.5),p_perm=pperm)
    print(name,r); out[name]=r
compare(a.wx=="rain",a.wx=="clear","rain_vs_clear")
compare(a.surf=="wet",a.surf=="dry","wet_vs_dry")
# 3. crash type mix by weather
mix=pd.crosstab(a.wx,a.ctype,normalize="index")*100; print(mix.round(2)); out["mix"]=mix.round(2).reset_index().to_dict("records")
mixf=pd.crosstab([a.wx,a.ctype],a.fatal); mixf["per1000"]=mixf[1]/(mixf[0]+mixf[1])*1000; print(mixf)
out["mix_fatal"]=mixf.reset_index().astype({"wx":str,"ctype":str}).to_dict("records")
# light mix
lm=pd.crosstab(a.wx,a.light,normalize="index")*100; print(lm.round(1)); out["lightmix"]=lm.round(2).reset_index().to_dict("records")
# 4. logistic regression grouped
d=a[a.hb!="nan"]
grp=d.groupby(["wx","surf","light","hb","ctype","road","year"]).fatal.agg(["sum","count"]).reset_index()
grp=grp[grp["count"]>0]
X=pd.get_dummies(grp[["wx","surf","light","hb","ctype","road"]].assign(year=grp.year.astype(str)),drop_first=False)
base=["wx_clear","surf_dry","light_day","hb_10-15","ctype_vehicle_vehicle","road_"+d.road.value_counts().index[0],"year_2018"]
X=X.drop(columns=base).astype(float); X=sm.add_constant(X)
y=np.column_stack([grp["sum"],grp["count"]-grp["sum"]])
m=sm.GLM(y,X,family=sm.families.Binomial()).fit()
ci=m.conf_int(); res=pd.DataFrame({"OR":np.exp(m.params),"lo":np.exp(ci[0]),"hi":np.exp(ci[1]),"p":m.pvalues})
print(res.round(4)); out["logit"]=res.round(5).reset_index().to_dict("records"); out["logit_base"]=base
# crude ORs for comparison
m0=sm.GLM(y,sm.add_constant(X[["wx_rain","wx_cloudy","wx_other"]]),family=sm.families.Binomial()).fit()
out["crude_rain_OR"]=[float(np.exp(m0.params["wx_rain"])),*np.exp(m0.conf_int().loc["wx_rain"]).tolist()]
print("crude",out["crude_rain_OR"])
# per year rain vs clear
py=[]
for yv in range(2018,2026):
    s=a[a.year==yv]; r=s[s.wx=="rain"].fatal.mean()*1000; c=s[s.wx=="clear"].fatal.mean()*1000; py.append([yv,r,c,(s.wx=="rain").mean()*100])
print(py); out["per_year"]=py
json.dump(out,open("stats.json","w"),default=float,indent=1,ensure_ascii=False)
