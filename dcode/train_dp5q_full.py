"""
Production-Skript zum Trainieren des DP5q-Quantilsnetzwerks
auf der vollstaendigen DCode/NMRShiftDB2-Datenbank.
"""

import os
import sys
import time
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import Ridge

def parse_dcode(dcode_str):
    if not isinstance(dcode_str, str) or '@' not in dcode_str:
        return None
    
    parts = dcode_str.split('@')
    target = parts[0]
    sphere = parts[1].split('#') if len(parts) > 1 else []
    sphere = [s for s in sphere if s]
    
    target_type = target[:2]
    is_sp3 = 1.0 if target_type == 'C4' else 0.0
    is_sp2 = 1.0 if target_type == 'C3' else 0.0
    is_sp  = 1.0 if target_type == 'C2' else 0.0
    
    is_ring = 1.0 if len(target) > 2 and target[2] == 'r' else 0.0
    is_chiral = 1.0 if len(target) > 3 and target[3:] in ['CW', 'CC'] else 0.0
    
    bonded = sphere[:4]
    n_bonded_H = sum(1 for s in bonded if s == 'H')
    n_bonded_O = sum(1 for s in bonded if s.startswith('O'))
    n_bonded_N = sum(1 for s in bonded if s.startswith('N'))
    n_bonded_Hal = sum(1 for s in bonded if any(s.startswith(x) for x in ['F', 'Cl', 'Br', 'I']))
    n_bonded_C = sum(1 for s in bonded if s.startswith('C'))
    
    n_total_sphere = len(sphere)
    n_sphere_H = sum(1 for s in sphere if s == 'H')
    n_sphere_O = sum(1 for s in sphere if s.startswith('O'))
    n_sphere_N = sum(1 for s in sphere if s.startswith('N'))
    n_sphere_Hal = sum(1 for s in sphere if any(s.startswith(x) for x in ['F', 'Cl', 'Br', 'I']))
    n_sphere_C = sum(1 for s in sphere if s.startswith('C'))
    n_sphere_ring = sum(1 for s in sphere if 'r' in s)
    
    return [
        is_sp3, is_sp2, is_sp, is_ring, is_chiral,
        n_bonded_H, n_bonded_O, n_bonded_N, n_bonded_Hal, n_bonded_C,
        n_total_sphere, n_sphere_H, n_sphere_O, n_sphere_N, n_sphere_Hal, n_sphere_C, n_sphere_ring
    ]

class MonotonicResidualQuantileNet(nn.Module):
    """
    Prognostiziert monotone Quantile der chemischen Verschiebung.
    Eingabe: X (17 DCode-Merkmale) + base_pred (1 Merkmal) = 18 Eingaenge.
    Ausgabe: 7 Quantile [q05, q10, q25, q50, q75, q90, q95].
    """
    def __init__(self, in_features=18):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU()
        )
        self.head = nn.Linear(32, 7)
        self.softplus = nn.Softplus()
        
    def forward(self, x):
        h = self.shared(x)
        out = self.head(h)
        median = out[:, 0:1]
        
        # Linke Deltas (q50 -> q25 -> q10 -> q05)
        d_l1 = self.softplus(out[:, 1:2])
        d_l2 = self.softplus(out[:, 2:3])
        d_l3 = self.softplus(out[:, 3:4])
        
        q25 = median - d_l1
        q10 = q25 - d_l2
        q05 = q10 - d_l3
        
        # Rechte Deltas (q50 -> q75 -> q90 -> q95)
        d_r1 = self.softplus(out[:, 4:5])
        d_r2 = self.softplus(out[:, 5:6])
        d_r3 = self.softplus(out[:, 6:7])
        
        q75 = median + d_r1
        q90 = q75 + d_r2
        q95 = q90 + d_r3
        
        return torch.cat([q05, q10, q25, median, q75, q90, q95], dim=1)

def pinball_loss(preds, targets, quantiles):
    err = targets - preds
    q = quantiles.unsqueeze(0)
    loss = torch.max(q * err, (q - 1.0) * err)
    return loss.mean()

def find_csv():
    # Suche die neueste DCode-CSV im Verzeichnis codes/
    csvs = glob.glob(os.path.join("codes", "*.csv"))
    if not csvs:
        # Fallback auf direktes Verzeichnis
        csvs = glob.glob("*.csv")
    if not csvs:
        raise FileNotFoundError("Keine CSV-Datei im Ordner 'codes/' gefunden!")
    # Sortiere nach Groesse oder Name (neueste)
    csvs.sort(key=os.path.getmtime, reverse=True)
    return csvs[0]

def train_production_model(max_rows=None):
    print("=" * 65)
    print("  DP5q Quantilsnetzwerk - Training auf DCode-Gesamtdatensatz")
    print("=" * 65)
    t0 = time.time()
    
    csv_path = find_csv()
    print(f"[1/5] Lade Datensatz aus: {csv_path}")
    if max_rows:
        df = pd.read_csv(csv_path, nrows=max_rows)
    else:
        df = pd.read_csv(csv_path)
    print(f"      Gelesene Zeilen: {len(df):,}")
    
    print("[2/5] Extrahiere 17-dimensionale topologische Merkmale...")
    feats, shifts = [], []
    for _, row in df.iterrows():
        f = parse_dcode(row['DCode'])
        s = row['Shift']
        if f is not None and not np.isnan(s) and -50.0 <= s <= 300.0:
            feats.append(f)
            shifts.append(float(s))
            
    X_raw = np.array(feats, dtype=np.float32)
    y_raw = np.array(shifts, dtype=np.float32).reshape(-1, 1)
    n_samples = len(X_raw)
    print(f"      Gueltige Datenpunkte fuer Training: {n_samples:,}")
    
    print("[3/5] Fitte Ridge-Basisschaetzer fuer Feature-Erweiterung...")
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_raw, y_raw.ravel())
    y_pred_base = ridge.predict(X_raw).reshape(-1, 1).astype(np.float32)
    
    X_full = np.hstack([X_raw, y_pred_base])
    
    # Train / Val Split (85% Train / 15% Val)
    indices = np.random.RandomState(42).permutation(n_samples)
    n_train = int(0.85 * n_samples)
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    
    X_train, X_val = X_full[train_idx], X_full[val_idx]
    y_train, y_val = y_raw[train_idx], y_raw[val_idx]
    
    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-6
    
    X_train_norm = (X_train - feat_mean) / feat_std
    X_val_norm = (X_val - feat_mean) / feat_std
    
    X_tr_t = torch.tensor(X_train_norm, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val_norm, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    
    taus = torch.tensor([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95], dtype=torch.float32)
    
    print(f"[4/5] Trainiere MonotonicResidualQuantileNet ({len(train_idx):,} Train, {len(val_idx):,} Val)...")
    model = MonotonicResidualQuantileNet(in_features=X_full.shape[1])
    optimizer = optim.AdamW(model.parameters(), lr=0.006, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    dataset = torch.utils.data.TensorDataset(X_tr_t, y_tr_t)
    batch_size = 512
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    epochs = 20
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            preds = model(bx)
            loss = pinball_loss(preds, by, taus)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(bx)
            
        model.eval()
        with torch.no_grad():
            v_preds = model(X_val_t)
            v_loss = pinball_loss(v_preds, y_val_t, taus).item()
            scheduler.step(v_loss)
            
        if epoch % 5 == 0 or epoch == 1:
            print(f"      Epoche {epoch:2d}/{epochs}: Train-Loss = {total_loss/len(train_idx):.4f} | Val-Loss = {v_loss:.4f}")
            
    # Validierungs-Auswertung
    model.eval()
    with torch.no_grad():
        final_preds = model(X_val_t).numpy()
        y_val_np = y_val_t.numpy()
        
    print("\n[5/5] Validierungsergebnis der Konfidenzintervalle:")
    tau_names = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    for i, t in enumerate(tau_names):
        cov = np.mean(y_val_np <= final_preds[:, i:i+1]) * 100
        print(f"      Quantil {t*100:4.1f}% (Soll) --> Tatsaechliche Abdeckung: {cov:5.2f}%")
        
    in_50 = np.mean((y_val_np >= final_preds[:, 2:3]) & (y_val_np <= final_preds[:, 4:5])) * 100
    in_90 = np.mean((y_val_np >= final_preds[:, 0:1]) & (y_val_np <= final_preds[:, 6:7])) * 100
    print(f"      -> 50%-Kern Abdeckung: {in_50:.2f}% (Ideal: 50.0%)")
    print(f"      -> 90%-CI   Abdeckung: {in_90:.2f}% (Ideal: 90.0%)")
    
    # Speichern des Modells
    os.makedirs('models', exist_ok=True)
    save_path = os.path.join('models', 'dp5q_model.pt')
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'feat_mean': feat_mean,
        'feat_std': feat_std,
        'taus': [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95],
        'in_features': X_full.shape[1],
        'base_ridge_coef': ridge.coef_,
        'base_ridge_intercept': ridge.intercept_,
        'trained_samples': n_samples,
        'dataset_source': os.path.basename(csv_path)
    }
    torch.save(checkpoint, save_path)
    print("\n" + "=" * 65)
    print(f"  Training erfolgreich abgeschlossen in {time.time() - t0:.1f} s!")
    print(f"  Gespeichert in: {save_path} ({os.path.getsize(save_path)/1024:.1f} KB)")
    print(f"  Trainiert auf {n_samples:,} Datenpunkten.")
    print("=" * 65)

if __name__ == '__main__':
    train_production_model()
