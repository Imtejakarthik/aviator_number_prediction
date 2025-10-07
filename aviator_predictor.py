import pandas as pd
import numpy as np
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import time
import joblib
from tqdm.auto import tqdm
import torch.amp as amp

DATASET1_PATH = r"C:\Users\tejak\Downloads\APM\multipliers.csv"
DATASET2_PATH = r"C:\Users\tejak\Downloads\APM\aviator_dataset_clean.csv"
MODEL_PATH = "aviatorhackist_lstm_pytorch.pt"
SCALER_PATH = "scalerist.pkl"

SEQ_LENGTH = 4
BATCH_SIZE = 128  # Adjust upward if GPU memory permits
EPOCHS = 10
CAP_MULTIPLIER = 150
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class AviatorDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

class BiLSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True)
        self.fc1 = nn.Linear(hidden_size*2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out.squeeze()

def load_and_cap(path, cap=CAP_MULTIPLIER):
    df = pd.read_csv(path)
    if "target" in df.columns:
        col = "target"
    elif "Multiplier" in df.columns:
        col = "Multiplier"
        df.rename(columns={"Multiplier": "target"}, inplace=True)
    else:
        raise ValueError(f"'target' or 'Multiplier' column not found in {path}")
    df['target'] = df['target'].clip(upper=cap)
    return df

def make_sequence_data(df, window=SEQ_LENGTH):
    mts = df['target'].values
    X, y = [], []
    for i in range(window, len(mts)):
        X.append(mts[i-window:i])
        y.append(mts[i])
    return np.array(X), np.array(y)

def normalize_train_val(X_train, X_val):
    scaler = StandardScaler()
    X_train_flat = X_train.reshape(-1,1)
    X_val_flat = X_val.reshape(-1,1)
    scaler.fit(X_train_flat)
    X_train_norm = scaler.transform(X_train_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_val_flat).reshape(X_val.shape)
    return X_train_norm, X_val_norm, scaler

scaler_amp = amp.GradScaler()

def train_model(model, dataloader, criterion, optimizer):
    model.train()
    total_loss = 0
    loop = tqdm(dataloader, leave=False, ncols=80, desc="Batch training")
    for X_batch, y_batch in loop:
        X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        with amp.autocast(device_type='cuda'):
            outputs = model(X_batch.unsqueeze(-1))
            loss = criterion(outputs, y_batch)
        scaler_amp.scale(loss).backward()
        scaler_amp.step(optimizer)
        scaler_amp.update()
        total_loss += loss.item() * X_batch.size(0)
        loop.set_postfix(loss=loss.item())
    return total_loss / len(dataloader.dataset)

def evaluate_model(model, dataloader):
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch.unsqueeze(-1)).cpu().numpy()
            ys.extend(y_batch.numpy())
            preds.extend(outputs)
    return r2_score(ys, preds)

def save_model(model, path):
    torch.save(model.state_dict(), path)

def load_model(path):
    model = BiLSTMModel()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model

def save_scaler(scaler, path):
    joblib.dump(scaler, path)

def load_scaler(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

def compute_multiplier_chances(dfs, cap=CAP_MULTIPLIER):
    targets = []
    for df in dfs:
        targets.extend(df['target'].clip(upper=cap).values)
    targets = np.array(targets)
    total = len(targets)
    chances = {}
    chances['Min X (1x)'] = np.sum(targets == 1) / total * 100
    chances['Conservative (1x - 3x)'] = np.sum((targets >= 1) & (targets <= 3)) / total * 100
    chances['Moderate (3x - 15x)'] = np.sum((targets > 3) & (targets <= 15)) / total * 100
    chances['High Risk (20x - 50x)'] = np.sum((targets >= 20) & (targets <= 50)) / total * 100
    chances['Theoretical Max (>50x)'] = np.sum(targets > 50) / total * 100
    return chances

def predict_next_multiplier(input_vals):
    base = np.mean(input_vals)
    conservative_pred = max(1.0, min(base * 1.1, 3.0))
    moderate_pred = max(3.0, min(base * 2.0, 15.0))
    high_risk_pred = max(20.0, min(base * 3.5, 50.0))
    return conservative_pred, moderate_pred, high_risk_pred

def main():
    print("Aviator Multiplier Predictor and Range Probability CLI")
    print("-----------------------------------------------------")

    print("Loading and analyzing datasets...")
    df1 = load_and_cap(DATASET1_PATH)
    df2 = load_and_cap(DATASET2_PATH)

    chances = compute_multiplier_chances([df1, df2])
    print("Empirical multiplier range chances based on data:")
    for k, v in chances.items():
        print(f"{k}: {v:.2f}%")

    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("\nLoading pretrained model and scaler...")
        model = load_model(MODEL_PATH)
        scaler = load_scaler(SCALER_PATH)
    else:
        print("\nTraining model from combined datasets...")
        X1, y1 = make_sequence_data(df1)
        X2, y2 = make_sequence_data(df2)
        X = np.concatenate([X1, X2], axis=0)
        y = np.concatenate([y1, y2], axis=0)

        print(f"Total sequences: {len(y)}")

        train_len = int(len(X) * 0.8)
        val_len = len(X) - train_len
        X_train, X_val = X[:train_len], X[train_len:]
        y_train, y_val = y[:train_len], y[train_len:]

        X_train_norm, X_val_norm, scaler = normalize_train_val(X_train, X_val)
        save_scaler(scaler, SCALER_PATH)

        train_ds = AviatorDataset(X_train_norm, y_train)
        val_ds = AviatorDataset(X_val_norm, y_val)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=4, pin_memory=True)

        model = BiLSTMModel().to(DEVICE)
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

        best_val_loss = float('inf')
        patience = 20
        trials = 0

        from tqdm.auto import tqdm

        for epoch in tqdm(range(EPOCHS), desc='Epochs', ncols=90):
            train_loss = train_model(model, train_loader, criterion, optimizer)

            model.eval()
            val_loss = 0
            with torch.no_grad():
                for X_val_batch, y_val_batch in val_loader:
                    X_val_batch, y_val_batch = X_val_batch.to(DEVICE), y_val_batch.to(DEVICE)
                    outputs = model(X_val_batch.unsqueeze(-1))
                    loss = criterion(outputs, y_val_batch)
                    val_loss += loss.item() * X_val_batch.size(0)
            val_loss /= len(val_loader.dataset)

            tqdm.write(f"Epoch {epoch+1} Train Loss: {train_loss:.5f} Val Loss: {val_loss:.5f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                trials = 0
                save_model(model, MODEL_PATH)
            else:
                trials += 1
                if trials >= patience:
                    print("\nEarly stopping triggered.")
                    break

    print("\nTo predict the next multiplier: Enter the last 4 multipliers (comma-separated):")

    while True:
        inp = input("Enter 4 multipliers (e.g. 1.8,2.4,8.1,3.7) or 'exit' to quit: ")
        if inp.lower().strip() == "exit":
            print("Exiting Predictor. Goodbye!")
            break
        try:
            vals = [float(x.strip()) for x in inp.split(",")]
            if len(vals) != SEQ_LENGTH:
                print(f"Please enter exactly {SEQ_LENGTH} numbers.")
                continue

            if scaler is not None:
                vals_norm = scaler.transform(np.array(vals).reshape(-1, 1)).flatten()
            else:
                vals_norm = vals

            model.eval()
            with torch.no_grad():
                input_tensor = torch.tensor(vals_norm, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
                pred_norm = model(input_tensor).item()

            if scaler is not None:
                pred = scaler.inverse_transform([[pred_norm]])[0][0]
            else:
                pred = pred_norm

            cons_pred, mod_pred, high_pred = predict_next_multiplier(vals)

            print(f"\nModel predicted multiplier: {pred:.3f}")
            print(f"Conservative (1x - 2x) prediction suggestion: {cons_pred:.3f}")
            print(f"Moderate (2x - 15x) prediction suggestion: {mod_pred:.3f}")
            print(f"High risk (15x - 50x) prediction suggestion: {high_pred:.3f}\n")


        except Exception as e:
            print(f"Error: {e}\nPlease enter valid numbers.")

if __name__ == "__main__":
    main()
