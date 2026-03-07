import geopandas as gpd
import pandas as pd

# insert df
gdf_2021 = gpd.read_file('data/SHP/SLL_2021/SLL_2021.shp')
gdf_2011 = gpd.read_file('data/SHP/SLL_2011/SLL2011_wgs84_EURO.shp')

# variable selection
gdf_2021 = gdf_2021[["SLL_2021", "C_SLL_N"]]
gdf_2021.rename(columns={"SLL_2021": "NomSLL_2021"}, inplace=True)
gdf_2021.rename(columns={"C_SLL_N": "CodSLL_2021"}, inplace=True)

gdf_2011=gdf_2011[["DEN_SLL_20", "SLL_2011"]]
gdf_2011.rename(columns={"DEN_SLL_20": "NomSLL_2011"}, inplace=True)
gdf_2011.rename(columns={"SLL_2011": "CodSLL_2011"}, inplace=True)

# Merge
sll_total = pd.merge(
    gdf_2011,
    gdf_2021,
    left_on="CodSLL_2011",
    right_on="CodSLL_2021",
    how="outer"
)

# Save
sll_total.to_excel("data/raw/sll_2011_2021.xlsx", index=False)
sll_total.to_csv("data/raw/conversion_sll_2011_2021.csv", index=False)
print("file saved")


