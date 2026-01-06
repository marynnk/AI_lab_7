from mpl_toolkits.basemap import Basemap

def prepare_map(longitude, latitude):
    map = Basemap(projection='merc', resolution='l', area_thresh=1000.0, llcrnrlon=longitude[0],
                  urcrnrlon=longitude[1],
                  llcrnrlat=latitude[0],
                  urcrnrlat=latitude[1]
                  )
    map.drawcoastlines()
    map.drawcountries()
    map.drawmapboundary()
    map.fillcontinents(color='grey', alpha=0.3)
    map.shadedrelief()
    return map