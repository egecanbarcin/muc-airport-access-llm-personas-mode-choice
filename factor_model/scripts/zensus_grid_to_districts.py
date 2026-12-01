"""Assign Zensus 2022 100 m grid cells to NUTS-3 districts; district population, population-weighted
distance to MUC and settlement density (basis of zones_public.csv and origins_1km_BY_BW.csv)."""
import pandas as pd, geopandas as gpd, numpy as np
g=pd.read_csv('factor_model/data_public/Zensus2022_Bevoelkerungszahl_100m-Gitter.csv',sep=';',usecols=['x_mp_100m','y_mp_100m','Einwohner'])
print(len(g), g.Einwohner.sum(), g.Einwohner.dtype)
n=gpd.read_file('factor_model/data_public/nutsrg_3.json  # Eurostat Nuts2json 2021, 3035, 1:3M'); n=n[n.id.str.startswith('DE')].set_crs(3035,allow_override=True)
pts=gpd.GeoDataFrame(g,geometry=gpd.points_from_xy(g.x_mp_100m,g.y_mp_100m),crs=3035)
j=gpd.sjoin(pts,n[['id','na','geometry']],how='left',predicate='within')
print("unassigned pop share", j[j.id.isna()].Einwohner.sum()/j.Einwohner.sum())
# assign unassigned to nearest
un=j.id.isna()
if un.any():
    nn=gpd.sjoin_nearest(pts[un.values],n[['id','na','geometry']],how='left')
    nn=nn[~nn.index.duplicated()]
    j.loc[un,'id']=nn.id.values; j.loc[un,'na']=nn.na.values
j=j.drop(columns='geometry')
j.to_pickle('factor_model/data_public/grid_nuts.pkl')
# MUC airport (terminal area) in EPSG:3035
ap=gpd.GeoSeries(gpd.points_from_xy([11.7861],[48.3537]),crs=4326).to_crs(3035).iloc[0]
j['d_km']=np.hypot(j.x_mp_100m-ap.x,j.y_mp_100m-ap.y)/1000
z=j.groupby(['id','na']).apply(lambda t: pd.Series({'pop':t.Einwohner.sum(),'cells':len(t),
   'cx':np.average(t.x_mp_100m,weights=t.Einwohner),'cy':np.average(t.y_mp_100m,weights=t.Einwohner),
   'dist_pw_km':np.average(t.d_km,weights=t.Einwohner)}),include_groups=False).reset_index()
z['density_settled']=z['pop']/z.cells*100   # inhabitants per km2 of populated area (1 cell=0.01 km2)
c=gpd.GeoSeries(gpd.points_from_xy(z.cx,z.cy),crs=3035).to_crs(4326)
z['lon']=c.x.round(5); z['lat']=c.y.round(5)
z.to_csv('factor_model/data_public/nuts3_population.csv',index=False)
print(z.sort_values('pop',ascending=False).head(8).round(1).to_string()); print(z['pop'].sum(), len(z))
