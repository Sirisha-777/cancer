# import os
# import numpy as np
# from PIL import Image
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.decomposition import PCA

# from qiskit.circuit.library import zz_feature_map
# from qiskit_aer import AerSimulator
# from qiskit_aer.primitives import Sampler as AerSampler
# from qiskit_machine_learning.state_fidelities import ComputeUncompute
# from qiskit_machine_learning.kernels import FidelityQuantumKernel
# from qiskit_machine_learning.algorithms import QSVC

# # base_dir = "Brain_Cancer raw MRI data"
# # classes = ["brain_glioma", "brain_menin", "brain_tumor"]

# # x, y = [], []

# # for label, folder_name in enumerate(classes):
# #     folder_path = os.path.join(base_dir, folder_name)
# #     for filename in os.listdir(folder_path)[:40]:
# #         if filename.lower().endswith((".png", ".jpg", ".jpeg")):
# #             img_path = os.path.join(folder_path, filename)
# #             img = Image.open(img_path).convert("L").resize((32, 32))
# #             x.append(np.array(img).flatten())
# #             y.append(label)

# # x = np.array(x)
# # y = np.array(y)
# # print(f"Loaded {len(x)} images across {len(classes)} classes.")

# base_dir = "Brain_Cancer raw MRI data"
# x, y, classes = [], [], []

# # Automatically walk through all subfolders inside Brain_Cancer raw MRI data
# for root, dirs, files in os.walk(base_dir):
#     img_files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
#     if img_files:
#         folder_name = os.path.basename(root)
#         if folder_name not in classes:
#             classes.append(folder_name)
#         label = classes.index(folder_name)
#         for filename in img_files[:40]:  # Up to 40 images per class for fast simulation
#             img_path = os.path.join(root, filename)
#             img = Image.open(img_path).convert("L").resize((32, 32))
#             x.append(np.array(img).flatten())
#             y.append(label)

# x = np.array(x)
# y = np.array(y)
# print("Detected classes:", classes)
# print(f"Loaded {len(x)} images across {len(classes)} classes.")

# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# scaler = MinMaxScaler()
# x_train = scaler.fit_transform(x_train)
# x_test = scaler.transform(x_test)

# n_qubits = 3
# pca = PCA(n_components=n_qubits)
# x_train = pca.fit_transform(x_train)
# x_test = pca.transform(x_test)

# backend = AerSimulator()
# print("Running locally on:", backend.name)

# feature_map = zz_feature_map(feature_dimension=n_qubits, reps=2)
# sampler = AerSimulator()
# fidelity = ComputeUncompute(sampler=sampler)
# quantum_kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)

# qsvc = QSVC(quantum_kernel=quantum_kernel)
# qsvc.fit(x_train, y_train)

# print("Brain MRI Quantum Classification Accuracy:", round(qsvc.score(x_test, y_test), 2))


# import os
# import numpy as np
# from PIL import Image
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import MinMaxScaler
# from sklearn.decomposition import PCA

# from qiskit.circuit.library import zz_feature_map
# from qiskit_machine_learning.kernels import FidelityQuantumKernel
# from qiskit_machine_learning.algorithms import QSVC

# # script_dir = os.path.dirname(os.path.abspath(_10253_))
# base_dir = "Brain_Cancer raw MRI data"

# x, y, classes = [], [], []

# # 1. Load MRI images from subfolders
# for root, dirs, files in os.walk(base_dir):
#     img_files = [f for f in files if f.lower().endswith((".png", ".jpg", ".jpeg"))]
#     if img_files:
#         folder_name = os.path.basename(root)
#         if folder_name not in classes:
#             classes.append(folder_name)
#         label = classes.index(folder_name)                       
#         for filename in img_files[:40]:
#             img_path = os.path.join(root, filename)
#             img = Image.open(img_path).convert("L").resize((32, 32))
#             x.append(np.array(img).flatten())
#             y.append(label)

# x = np.array(x)
# y = np.array(y)
# print("Detected classes:", classes)
# print(f"Loaded {len(x)} images across {len(classes)} classes.")

# # 2. Split, scale, and compress 1024 pixels down to 3 qubits
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# scaler = MinMaxScaler()
# x_train = scaler.fit_transform(x_train)
# x_test = scaler.transform(x_test)

# n_qubits = 3
# pca = PCA(n_components=n_qubits)
# x_train = pca.fit_transform(x_train)
# x_test = pca.transform(x_test)

# # 3. Build Quantum Feature Map & Quantum Kernel (uses Qiskit's built-in local statevector simulator)
# feature_map = zz_feature_map(feature_dimension=n_qubits, reps=2)
# quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

# # 4. Train and evaluate QSVC
# qsvc = QSVC(quantum_kernel=quantum_kernel)
# qsvc.fit(x_train, y_train)

# print("Brain MRI Quantum Classification Accuracy:", round(qsvc.score(x_test, y_test), 2))

import os
import numpy as np
from PIL import Image
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

from qiskit.circuit.library import zz_feature_map
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

x_sub, y_sub = make_classification(
    n_samples=60,
    n_features=30,
    n_informative=10,
    n_classes=2,
    random_state=42
)
target_names = ["malignant", "benign"]

# data = load_breast_cancer()
# x = data.data
# y = data.target

# x_sub, _, y_sub, _ = train_test_split(
#     x, y, train_size=60, random_state=42, stratify=y
# )

x_train, x_test, y_train, y_test = train_test_split(
    x_sub, y_sub, test_size=0.25, random_state=42, stratify=y_sub
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.fit_transform(x_test)

n_qubits = 3
pca = PCA(n_components=n_qubits)
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

feature_map = zz_feature_map(feature_dimension=n_qubits, reps=2)

quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

qsvc = QSVC(quantum_kernel=quantum_kernel)
qsvc.fit(x_train, y_train)

accuracy = round(qsvc.score(x_test, y_test), 2)
print(f"Quantum Cancer Diagnosis Accuracy: {accuracy *100}%")

sample_patient = x_test[0].reshape(1, -1)
prediction = qsvc.predict(sample_patient)[0]
# diagnosis = data.target_names[prediction]
print(f"Sample Patient Prediction: {target_names[prediction]}")
