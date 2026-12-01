import pandas as pd, numpy as np, sys
import zipfile, os; Z='factor_model/data_public/r5r/gtfs_regional_rail.zip'; D='factor_model/data_public/_gtfs_rv_unzipped/'; os.makedirs(D, exist_ok=True); zipfile.ZipFile(Z).extractall(D); DAY='20261202'; WD='wednesday'
cal=pd.read_csv(D+'calendar.txt',dtype=str); cd=pd.read_csv(D+'calendar_dates.txt',dtype=str)
act=set(cal[(cal[WD]=='1')&(cal.start_date<=DAY)&(cal.end_date>=DAY)].service_id)
x=cd[cd.date==DAY]; act|=set(x[x.exception_type=='1'].service_id); act-=set(x[x.exception_type=='2'].service_id)
trips=pd.read_csv(D+'trips.txt',dtype=str); trips=trips[trips.service_id.isin(act)]
routes=pd.read_csv(D+'routes.txt',dtype=str)
stops=pd.read_csv(D+'stops.txt',dtype=str); 
AP=set(stops[(stops.stop_id=='12a6')|(stops.parent_station=='12a6')].stop_id)
print('airport stop ids',AP, stops[stops.stop_id.isin(AP)][['stop_name','stop_lat','stop_lon']].values.tolist())
st=pd.read_csv(D+'stop_times.txt',dtype={'trip_id':str,'stop_id':str},usecols=['trip_id','arrival_time','departure_time','stop_id','stop_sequence'])
st=st[st.trip_id.isin(set(trips.trip_id))]
ap=st[st.stop_id.isin(AP)][['trip_id','arrival_time','stop_sequence']].rename(columns={'arrival_time':'arr_ap','stop_sequence':'seq_ap'})
s=st.merge(ap,on='trip_id'); s=s[s.stop_sequence<s.seq_ap]
def mins(t): h,m,_=t.split(':'); return int(h)*60+int(m)
s['arr_ap_min']=s.arr_ap.map(mins); s['dep_min']=s.departure_time.map(mins); s['ivt']=s.arr_ap_min-s.dep_min
s=s.merge(trips[['trip_id','route_id']],on='trip_id').merge(routes[['route_id','route_short_name']],on='route_id')
peak=s[(s.arr_ap_min>=6*60)&(s.arr_ap_min<9*60)]
g=s.groupby('stop_id').agg(first_arr_min=('arr_ap_min','min'),ivt_min=('ivt','min'),lines=('route_short_name',lambda v:','.join(sorted(set(v)))))
g['trains_per_h_6to9']=peak.groupby('stop_id').trip_id.nunique()/3
g=g.join(stops.set_index('stop_id')[['stop_name','stop_lat','stop_lon']]).fillna({'trains_per_h_6to9':0})
# merge platforms with same name
g=g.reset_index().groupby('stop_name').agg(lat=('stop_lat',lambda v:float(v.iloc[0])),lon=('stop_lon',lambda v:float(v.iloc[0])),
  trains_per_h=('trains_per_h_6to9','sum'),first_arr_min=('first_arr_min','min'),ivt_min=('ivt_min','min'),lines=('lines',lambda v:','.join(sorted(set(','.join(v).split(','))))))
g['first_arrival']=g.first_arr_min.map(lambda m:f"{m//60:02d}:{m%60:02d}")
g=g.reset_index(); g.to_csv('factor_model/data_public/airport_rail_stations.csv',index=False); g=g.set_index('stop_name')
print(len(g),'stations with a direct train to MUC on Wed 2 Dec 2026')
print(g.sort_values('trains_per_h',ascending=False).head(15)[['trains_per_h','first_arrival','ivt_min','lines']].to_string())
print(g.lines.str.split(',').explode().value_counts().head(10))
