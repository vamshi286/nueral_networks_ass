import os
import platform
import pkg_resources
import tensorflow as tf

os.makedirs("outputs/screenshots", exist_ok=True)

with open("outputs/screenshots/S1_environment.txt", "w") as f:
    f.write("===== ENVIRONMENT INFO =====\n")
    f.write(f"Username: {os.getlogin()}\n")
    f.write(f"OS: {platform.system()} {platform.release()}\n")
    f.write(f"Python: {platform.python_version()}\n")
    f.write(f"TensorFlow: {tf.__version__}\n\n")

    f.write("===== INSTALLED PACKAGES =====\n")
    for dist in pkg_resources.working_set:
        f.write(f"{dist.key}=={dist.version}\n")

print("Created → outputs/screenshots/S1_environment.txt")
