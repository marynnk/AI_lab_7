import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN, KMeans
import sklearn.utils

from map_helper import prepare_map

climate_df = pd.read_csv('./data/climate_summ.csv')

print('Climate dataframe first rows')
print(climate_df.head())

print('\nClimate dataframe info')
print(climate_df.info())

climate_df = climate_df.fillna(0)

print('\nClimate dataframe info after dropping NaN values')
print(climate_df.info())

plt.figure(figsize=(14, 10))
Long = [-140, -50]
Lat = [40, 65]

climate_df = climate_df[
    (climate_df['Long'] > Long[0]) & (climate_df['Long'] < Long[1]) & (climate_df['Lat'] > Lat[0]) & (
            climate_df['Lat'] < Lat[1])]

my_map = prepare_map(Long, Lat)

my_longs = climate_df.Long.values
my_lats = climate_df.Lat.values

X,Y = my_map(my_longs, my_lats)
climate_df['xm'] = X
climate_df['ym'] = Y

for (x,y) in zip(X,Y):
    my_map.plot(x,y, markerfacecolor=([1,0,0]), marker = 'o', markersize = 5, alpha = 0.75)


sklearn.utils.check_random_state(1000)
loc = [list(a) for a in zip(X,Y)]
loc = np.nan_to_num(loc)
scaler = StandardScaler()
loc = scaler.fit_transform(loc)

db = DBSCAN(eps=0.15, min_samples=10)
db.fit(loc)
mask = np.zeros_like(db.labels_, dtype=bool)
mask[db.core_sample_indices_] = True
labels = db.labels_ + 1

climate_df['DBSCAN_L_Clusters'] = labels
print('\nClimate dataframe with DBSCAN clusters')
print(climate_df[["Stn_Name", "Tx", "Tm", "DBSCAN_L_Clusters"]].head())

plt.figure(figsize=(15, 10))

my_map = prepare_map(Long, Lat)

colors = plt.get_cmap('jet')(np.linspace(0.0, 1.0, len(set(labels))))
for index,row in climate_df.iterrows():
    my_map.plot(row.xm, row.ym,markerfacecolor=colors[row.DBSCAN_L_Clusters],marker = 'o',markersize = 5,alpha = 0.75)

for i in range(len(set(labels))):
    cluster = climate_df[climate_df.DBSCAN_L_Clusters == i][["Stn_Name","Tm","xm","ym","DBSCAN_L_Clusters"]]
    xc = np.mean(cluster.xm)
    yc = np.mean(cluster.ym)
    Tavg = np.mean(cluster.Tm)
    plt.text(xc,yc,str(i),fontsize=30,color='red')
    print ("Cluster "+str(i)+', Avg Temp: '+ str(np.mean(cluster.Tm)))



climate_df = climate_df[['Stn_Name', 'Lat', 'Long', 'Tm']].dropna()

X = climate_df[['Lat', 'Long', 'Tm']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


n_clusters = 5

kmeans_random = KMeans(n_clusters=n_clusters, init='random', n_init=10, random_state=42)
climate_df['cluster_random'] = kmeans_random.fit_predict(X_scaled)

kmeans_plus = KMeans(n_clusters=n_clusters, init='k-means++', n_init=10, random_state=42)
climate_df['cluster_plus'] = kmeans_plus.fit_predict(X_scaled)

plt.figure(figsize=(12, 8))
my_map = prepare_map(Long, Lat)
plt.title('K-Means (Random Init)')
x, y = my_map(climate_df['Long'].values, climate_df['Lat'].values)
my_map.scatter(x, y, c=climate_df['cluster_random'], cmap='viridis',
                    s=30, edgecolors='k', zorder=5)


plt.figure(figsize=(12, 8))
my_map = prepare_map(Long, Lat)
plt.title('K-Means++')
x, y = my_map(climate_df['Long'].values, climate_df['Lat'].values)
my_map.scatter(x, y, c=climate_df['cluster_plus'], cmap='viridis',
                    s=30, edgecolors='k', zorder=5)

plt.show()

print(f"Inertia (Random): {kmeans_random.inertia_:.2f}")
print(f"Inertia (K-Means++): {kmeans_plus.inertia_:.2f}")