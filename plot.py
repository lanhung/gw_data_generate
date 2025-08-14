import numpy as np
import matplotlib.pyplot as plt

#加载数据
data = np.load("../data/all_events_data.npz", allow_pickle=True)
data_strain = data["data_strain"]
time_array = data["time_array"]
is_lensed = data["is_lensed"]

#可视化透镜事件与非透镜事件对比
idx_unlensed = 100 # 任意非透镜事件
idx_lensed = 2495 # 一个透镜事件

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(time_array[idx_unlensed], data_strain[idx_unlensed])
plt.title(f"Unlensed Event #{idx_unlensed}")
plt.xlabel("Time (s)")
plt.ylabel("Strain")

plt.subplot(1, 2, 2)
plt.plot(time_array[idx_lensed], data_strain[idx_lensed])
plt.title(f"Lensed Event #{idx_lensed}")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()