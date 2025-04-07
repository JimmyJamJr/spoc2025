import pandas as pd

# Create a list of launch sites with country, latitude, longitude, and site_name
launch_sites_data = [
    ("Russia", 59.328, 39.944, "Vologda-20 Missile Base"),
    ("Russia", 80.616, 58.049, "Ernst Krenkel Observatory"),
    ("Russia", 62.927, 40.574, "Plesetsk Cosmodrome"),
    ("Russia", 57.255, 33.069, "Gorodomlya Island"),
    ("Russia", 51.416, 128.116, "Svobodny Cosmodrome"),
    ("Russia", 48.567, 45.720, "Kapustin Yar"),
    ("Russia", 51.883, 128.334, "Vostochny Cosmodrome"),
    ("Russia", 51.884, 128.332, "Vostochny Cosmodrome Site 1A"),
    ("Russia", 51.885, 128.335, "Vostochny Cosmodrome Site 1S"),
    
    ("China", 40.958, 100.291, "Jiuquan Satellite Launch Center"),
    ("China", 37.590, 112.550, "Taiyuan Satellite Launch Center"),
    ("China", 28.246, 102.026, "Xichang Satellite Launch Center"),
    ("China", 19.614, 110.951, "Hainan Island Launch Site"),
    ("China", 39.847, 106.003, "Jilantai Missile Test Range"),
    
    ("Iran", 35.234, 53.922, "Imam Khomeini Space Center"),
    ("Iran", 34.640, 50.876, "Qom Space Center"),
    ("Iran", 35.243, 53.950, "Semnan Launch Pad"),
    ("Iran", 35.745, 50.949, "Mahdasht Space Center"),
    ("Iran", 34.985, 50.780, "Kenesht Canyon Missile Site"),
    ("Iran", 33.543, 51.128, "Panj Pelleh Missile Site")
]

launch_sites_df = pd.DataFrame(launch_sites_data, columns=["country", "latitude", "longitude", "site_name"])

csv_path = "UI Team/UI Design/launch_sites.csv"
launch_sites_df.to_csv(csv_path, index=False)