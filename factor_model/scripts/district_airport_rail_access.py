import pandas as pd, numpy as np, geopandas as gpd
from scipy.spatial import cKDTree
s=pd.read_csv('airport_rail_stations.csv'); s=s[~s.stop_name.str.contains('Flughafen')]
p=gpd.GeoSeries(gpd.points_from_xy(s.lon,s.lat),crs=4326).to_crs(3035); s['x']=p.x.values; s['y']=p.y.values
g=pd.read_pickle('grid_nuts.pkl'); g=g[g.id.str.startswith('DE2')&(g.Einwohner>0)]
t=cKDTree(s[['x','y']].values); dist,idx=t.query(g[['x_mp_100m','y_mp_100m']].values)
g['d_km']=dist/1000; g['tph']=s.trains_per_h.values[idx]
g['in1']=g.d_km<=1; g['in3']=g.d_km<=3
r=g.groupby(['id','na']).apply(lambda q: pd.Series({'pop':q.Einwohner.sum(),
   'share_pop_1km_direct_airport_train':np.average(q.in1,weights=q.Einwohner),
   'share_pop_3km_direct_airport_train':np.average(q.in3,weights=q.Einwohner),
   'mean_km_to_direct_airport_station':np.average(q.d_km,weights=q.Einwohner),
   'trains_per_h_nearest_within_3km':np.average(np.where(q.in3,q.tph,0),weights=q.Einwohner)}),include_groups=False).reset_index().rename(columns={'id':'nuts','na':'district'})
r.round(3).to_csv('/mnt/user-data/outputs/district_airport_rail_access.csv',index=False)
s.drop(columns=['x','y']).to_csv('/mnt/user-data/outputs/airport_rail_stations.csv',index=False)
mvv=pd.read_csv('/mnt/user-data/outputs/mvv_district_zones.csv')
m=r[r.nuts.isin(mvv.nuts)].merge(mvv[['nuts','district']].rename(columns={'district':'name'}),on='nuts')
print(m[['name','share_pop_1km_direct_airport_train','share_pop_3km_direct_airport_train','mean_km_to_direct_airport_station','trains_per_h_nearest_within_3km']].round(2).sort_values('share_pop_1km_direct_airport_train',ascending=False).to_string(index=False))
print('Bavaria: share of population within 1 km %.1f%%, 3 km %.1f%%'%(100*np.average(g.in1,weights=g.Einwohner),100*np.average(g.in3,weights=g.Einwohner)))
