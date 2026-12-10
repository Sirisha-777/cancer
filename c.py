# import pandas as pd
# from sklearn.preprocessing import LabelEncoder

# df = pd.read_csv("dataset.csv")
# df.columns = df.columns.str.strip()

# print("exact column names in your csv:", df.columns.tolist())

# df=df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
# df= df.dropna()

# possible_targets = ["diagnosis", "Diagnosis", "target", "Target", "class", "Class", "label", "Label", "outcome", "Outcome"]
# target_col = next((col for col in possible_targets if col in df.columns), None)

# if target_col is None:
#     raise ValueError(f"Could not find target column automatically. Pick one from this list: {df.columns.tolist()}")

# print(f"Using '{target_col}' as target column.")

# # 4. Separate target labels (y) and features (x)
# y_raw = df[target_col]
# x = df.drop(columns=[target_col]).values

# # 5. Encode labels into numbers
# encoder = LabelEncoder()
# y = encoder.fit_transform(y_raw)

# print("Features shape:", x.shape)
# print("Encoded labels sample:", y[:10])


# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, MinMaxScaler
# from sklearn.decomposition import PCA

# from qiskit.circuit.library import zz_feature_map
# from qiskit_machine_learning.kernels import FidelityQuantumKernel
# from qiskit_machine_learning.algorithms import QSVC

# # 1. Load data & remove empty columns/IDs
# df = pd.read_csv("breast-cancer.csv").dropna()
# #df = df.drop(columns=["id", "ID", "Unnamed: 32"], errors="ignore").dropna()

# # 2. First column = target (y), next 2 columns = features (x)
# # (If your target is the LAST column instead, change 0 to -1 and 1:3 to 0:2)
# y = LabelEncoder().fit_transform(df.iloc[:, -1])
# x = OrdinalEncoder().fit_transform(df.iloc[:, :-1])

# # 3. Split & scale
# x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# scaler = MinMaxScaler()
# x_train = scaler.fit_transform(x_train)
# x_test = scaler.transform(x_test)

# pca = PCA(n_components=3)
# x_train = pca.fit_transform(x_train)
# x_test = pca.transform(x_test)

# # 4. Run Qiskit QSVC
# feature_map = zz_feature_map(feature_dimension=3, reps=2)
# qsvc = QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=feature_map))
# qsvc.fit(x_train, y_train)

# print("Accuracy:", round(qsvc.score(x_test, y_test), 2))


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, MinMaxScaler
from sklearn.decomposition import PCA

from qiskit.circuit.library import zz_feature_map
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSampler
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.algorithms import QSVC

# 1. Initialize local quantum simulator backend (no IBM account or internet needed)
backend = AerSimulator()
print("Running locally on:", backend.name)

# 2. Load & preprocess dataset.csv
df = pd.read_csv("breast-cancer.csv").dropna(axis=1, how="all")
# df = pd.drop(columns=["id", "ID", "Unnamed: 32"], errors="ignore")
df = df.fillna("missing")

print("Total rows loaded:", len(df))

y = LabelEncoder().fit_transform(df.iloc[:, -1].astype(str))
x = OrdinalEncoder().fit_transform(df.iloc[:, :-1].astype(str))

# 3. Split, scale, and compress 9 features down to 3 qubits
x_sub, y_sub = x[:120], y[:120]
x_train, x_test, y_train, y_test = train_test_split(x_sub, y_sub, test_size=0.2, random_state=42)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

n_qubits = min(3, x_train.shape[1])
pca = PCA(n_components=n_qubits)
x_train = pca.fit_transform(x_train)
x_test = pca.transform(x_test)

# 4. Build Quantum Feature Map & Local Quantum Kernel
feature_map = zz_feature_map(feature_dimension=n_qubits, reps=2)
sampler = AerSampler()
fidelity = ComputeUncompute(sampler=sampler)
quantum_kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)

# 5. Train and evaluate QSVC
qsvc = QSVC(quantum_kernel=quantum_kernel)
qsvc.fit(x_train, y_train)

print("Local Quantum Simulator Accuracy:", round(qsvc.score(x_test, y_test), 2))
