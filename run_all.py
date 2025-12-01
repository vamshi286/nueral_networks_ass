import os

os.system("python scripts/download_data.py")
os.system("python scripts/environment_info.py")
os.system("python scripts/train_models.py")
os.system("python scripts/evaluate_models.py")

print("All outputs generated in /outputs folder!")
