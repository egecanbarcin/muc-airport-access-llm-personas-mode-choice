"""MiD 2023 personal-factor contrasts for air journeys (public MiD aggregates).
Source: sheet 'Aircraft cohort rates' of source_material/MiD2023_MUC_LLM_Comprehensive_EN_20261125.xlsx
(public 'Mobilitaet in Tabellen' tables: overnight journeys with aircraft as main mode, N = 9,475).
z = two-proportion z-value with an assumed design effect of 1.5."""
import pandas as pd, numpy as np
d=pd.read_excel('source_material/MiD2023_MUC_LLM_Comprehensive_EN_20261125.xlsx',sheet_name='Aircraft cohort rates',header=4)
d=d[d['Eligible stratum'].isin(['Yes','Baseline'])]
d=d.rename(columns={'Unweighted journeys (N)':'N','Car co-use':'car','Local PT co-use':'pt','Long-distance rail co-use':'rail'})
def get(a,c): return d[(d.Attribute==a)&(d.Category.str.startswith(c))].iloc[0]
pairs=[('Number of household cars','No car','2 cars','Household car: none vs 2'),
('Number of household cars','1 car','4 or more','Household car: 1 vs 4+'),
('Residential spatial type','Urban region - metropolis','Rural region - small','Area: metropolis vs rural village'),
('Age group','18-29','50-59','Age: 18-29 vs 50-59'),
('Monthly net household income','2,000 to under 3,000','More than 7,000','Income: 2-3k vs >7k EUR'),
('Number of household companions','No companion','3 companions','Party: alone vs 3 companions'),
('Car driving licence held','No','Yes','Licence: none vs yes'),
('Main journey purpose','Holiday','Business','Purpose: holiday vs business'),
('Journey destination region','Elsewhere in Europe','Outside Europe','Destination: Europe vs outside'),
('Number of nights away','1 overnight','8-14','Nights: 1 vs 8-14')]
deff=1.5; rows=[]
for a,c1,c2,lab in pairs:
    r1,r2=get(a,c1),get(a,c2)
    for m in ['car','pt']:
        p1,p2=r1[m],r2[m]; se=np.sqrt((p1*(1-p1)/r1.N+p2*(1-p2)/r2.N)*deff)
        rows.append((lab,m,round(100*p1,1),round(100*p2,1),round(100*(p2-p1),1),round((p2-p1)/se,1),int(r1.N),int(r2.N)))
pd.DataFrame(rows,columns=['contrast','mode','first','second','diff_pp','z','N1','N2']).to_csv('factor_model/data_public/mid_personal_factor_contrasts.csv',index=False)
