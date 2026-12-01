"""
DP5q Engine: Quantilsregression & Maximum-Likelihood-Zuordnung fuer 13C-NMR
Teil der mol_pirol NMR Prediction App.

Implementiert:
- Monotone Quantilsschaetzung bedingter chemischer Verschiebungen (q05 .. q95)
- Heteroskedastische Konfidenzintervalle (90%-CI und 50%-Kern)
- Symmetriebewusstes Maximum-Likelihood-Matching via Ungarischen Algorithmus (scipy.optimize.linear_sum_assignment)
- Atomare Guetebewertung (Ampel-System: Gruen / Gelb / Rot)
- Bayesianisch kalibrierter molekularer DP5q-Gesamtscore (0 - 100 %)
"""

import re
import os
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment
from rdkit import Chem

def parse_experimental_peaks(text_or_list):
    """
    Parst experimentelle NMR-Peaks aus einem String oder einer bestehenden Liste.
    Unterstuetzt Formate wie:
      '211.8, 162.5 (d, J = 246.9 Hz), 129.6 (d, J = 3.2 Hz), 128.2 (d, J = 8.1 Hz), 115.8...'
      oder einfache Zahlenlisten [211.8, 162.5, ...]
    
    Gibt eine Liste von Dicts zurueck:
    [
      {
        'shift': 162.5,
        'info': 'd, J = 246.9 Hz',
        'mult': 'd',
        'j_vals': [246.9],
        'display': '162.5 (d, J = 246.9 Hz)'
      }, ...
    ]
    """
    if not text_or_list:
        return []
    if isinstance(text_or_list, list):
        # Falls bereits Objekte oder Zahlen
        res = []
        for item in text_or_list:
            if isinstance(item, dict) and 'shift' in item:
                res.append(item)
            else:
                try:
                    val = float(item)
                    res.append({
                        'shift': val,
                        'info': '',
                        'mult': None,
                        'j_vals': [],
                        'display': f"{val:.2f}"
                    })
                except (ValueError, TypeError):
                    pass
        res.sort(key=lambda x: x['shift'], reverse=True)
        return res
        
    text = str(text_or_list).strip().replace(';', ',')
    pattern = re.compile(r'(?P<shift>\d+(?:\.\d+)?)\s*(?:\((?P<info>[^)]+)\))?')
    peaks = []
    for m in pattern.finditer(text):
        shift = float(m.group('shift'))
        info = m.group('info')
        mult = None
        j_vals = []
        if info:
            info_str = info.strip()
            mult_m = re.search(r'\b([sdtdqm]+)\b', info_str, re.I)
            if mult_m:
                mult = mult_m.group(1).lower()
            j_m = re.search(r'J\s*=\s*([0-9\.,\s/]+)(?:Hz)?', info_str, re.I)
            if j_m:
                j_str = j_m.group(1)
                for part in re.split(r'[,/]\s*', j_str):
                    part_clean = part.replace('Hz', '').strip()
                    try:
                        j_vals.append(float(part_clean))
                    except ValueError:
                        pass
            disp = f"{shift:.1f} ({info_str})"
        else:
            disp = f"{shift:.1f}" if shift % 1 != 0 else f"{shift:.0f}"
            
        peaks.append({
            'shift': shift,
            'info': info.strip() if info else '',
            'mult': mult,
            'j_vals': j_vals,
            'display': disp
        })
        
    peaks.sort(key=lambda x: x['shift'], reverse=True)
    return peaks


def compute_cf_coupling_cost(peak_item, bond_distance_to_f):
    """
    Berechnet eine zusaetzliche Penalisierung fuer die Zuordnung eines experimentellen Peaks
    zu einem Kohlenstoffatom basierend auf der 19F-13C Kopplungskonstante J_CF und dem Bindungsabstand zum Fluoratom.
    
    Typische 19F-13C Kopplungskonstanten in Aromaten/Alkenen:
      1J(C,F) ~ 240 - 290 Hz  (Abstand = 1 Bindung)
      2J(C,F) ~ 15 - 30 Hz    (Abstand = 2 Bindungen, z.B. ortho)
      3J(C,F) ~ 3 - 12 Hz     (Abstand = 3 Bindungen, z.B. meta)
      4J(C,F) ~ 1 - 4 Hz      (Abstand = 4 Bindungen, z.B. para)
      >4 Bindungen: praktisch 0 Hz (meist Singulett)
    """
    if bond_distance_to_f is None:
        return 0.0
    j_vals = peak_item.get('j_vals', [])
    if not j_vals:
        # Kein J angegeben: wenn es ein C direkt am F (1J) ist, aber keine riesige Kopplung vorliegt,
        # leichte Penalisierung, falls andere Peaks mit grossen J vorhanden sind.
        return 0.0
        
    j_max = max(j_vals)
    penalty = 0.0
    if j_max >= 150.0:
        # Eindeutige 1J(C,F) Kopplung
        if bond_distance_to_f != 1:
            penalty += 80.0
    elif 15.0 <= j_max < 150.0:
        # Typische 2J(C,F) Kopplung
        if bond_distance_to_f != 2:
            penalty += 35.0
    elif 3.0 <= j_max < 15.0:
        # Typische 3J(C,F) Kopplung (meta) oder ggf. 2J
        if bond_distance_to_f not in (2, 3):
            penalty += 20.0
    elif 0.5 <= j_max < 3.0:
        # Typische 4J(C,F) Kopplung (para) oder schwache 3J
        if bond_distance_to_f not in (3, 4):
            penalty += 10.0
            
    return penalty

class MonotonicResidualQuantileNet(nn.Module):
    """
    Monotones Quantils-Netzwerk.
    Garantiert q05 <= q10 <= q25 <= q50 <= q75 <= q90 <= q95 durch Softplus-Deltas.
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


def parse_dcode_string(dcode_str):
    """Parst einen DCode-String in einen 17-dimensionalen Merkmalsvektor."""
    if not isinstance(dcode_str, str) or '@' not in dcode_str:
        return [0.0] * 17
        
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


def extract_atom_features_from_mol(mol, atom_idx, conf=None):
    """
    Extrahiert die 17 Merkmale direkt aus einem RDKit-Molekuelobjekt,
    falls kein DCode-String vorliegt.
    """
    atom = mol.GetAtomWithIdx(atom_idx)
    hyb = str(atom.GetHybridization())
    is_sp3 = 1.0 if hyb == 'SP3' else 0.0
    is_sp2 = 1.0 if (hyb == 'SP2' or atom.GetIsAromatic()) else 0.0
    is_sp  = 1.0 if hyb == 'SP' else 0.0
    is_ring = 1.0 if atom.IsInRing() else 0.0
    is_chiral = 1.0 if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED else 0.0
    
    n_bonded_H = float(atom.GetTotalNumHs())
    neighbors = atom.GetNeighbors()
    n_bonded_O = sum(1.0 for n in neighbors if n.GetAtomicNum() == 8)
    n_bonded_N = sum(1.0 for n in neighbors if n.GetAtomicNum() == 7)
    n_bonded_Hal = sum(1.0 for n in neighbors if n.GetAtomicNum() in [9, 17, 35, 53])
    n_bonded_C = sum(1.0 for n in neighbors if n.GetAtomicNum() == 6)
    
    # 6 Angstroem Sphaere aus Conformer
    n_total_sphere = 10.0
    n_sphere_H = n_bonded_H * 2.0
    n_sphere_O = n_bonded_O
    n_sphere_N = n_bonded_N
    n_sphere_Hal = n_bonded_Hal
    n_sphere_C = 6.0
    n_sphere_ring = 4.0 if is_ring else 0.0
    
    if conf is not None:
        pos_target = np.array(conf.GetAtomPosition(atom_idx))
        n_total = 0
        s_H = 0
        s_O = 0
        s_N = 0
        s_Hal = 0
        s_C = 0
        s_ring = 0
        for i, a in enumerate(mol.GetAtoms()):
            if i == atom_idx: continue
            dist = np.linalg.norm(pos_target - np.array(conf.GetAtomPosition(i)))
            if dist < 6.0:
                n_total += 1
                anum = a.GetAtomicNum()
                if anum == 1: s_H += 1
                elif anum == 8: s_O += 1
                elif anum == 7: s_N += 1
                elif anum in [9, 17, 35, 53]: s_Hal += 1
                elif anum == 6: s_C += 1
                if a.IsInRing(): s_ring += 1
        n_total_sphere = float(n_total)
        n_sphere_H = float(s_H)
        n_sphere_O = float(s_O)
        n_sphere_N = float(s_N)
        n_sphere_Hal = float(s_Hal)
        n_sphere_C = float(s_C)
        n_sphere_ring = float(s_ring)
        
    return [
        is_sp3, is_sp2, is_sp, is_ring, is_chiral,
        n_bonded_H, n_bonded_O, n_bonded_N, n_bonded_Hal, n_bonded_C,
        n_total_sphere, n_sphere_H, n_sphere_O, n_sphere_N, n_sphere_Hal, n_sphere_C, n_sphere_ring
    ]


class DP5qEngine:
    """
    Hauptklasse fuer DP5q-Quantilsregression und Zuordnungsbewertung.
    """
    def __init__(self, model_path=None):
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path = os.path.join(base_dir, "models", "dp5q_model.pt")
            
        self.model_path = model_path
        self.is_ready = False
        self.taus = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        
        if os.path.exists(model_path):
            try:
                ckpt = torch.load(model_path, map_location=torch.device('cpu'), weights_only=False)
                self.feat_mean = ckpt['feat_mean']
                self.feat_std = ckpt['feat_std']
                self.base_ridge_coef = ckpt['base_ridge_coef']
                self.base_ridge_intercept = ckpt['base_ridge_intercept']
                
                self.net = MonotonicResidualQuantileNet(in_features=ckpt['in_features'])
                self.net.load_state_dict(ckpt['model_state_dict'])
                self.net.eval()
                self.is_ready = True
            except Exception as e:
                print(f"[DP5qEngine] Fehler beim Laden des Modells {model_path}: {e}")
        else:
            print(f"[DP5qEngine] Modelldatei nicht gefunden: {model_path}")

    def predict_atom_quantiles(self, dcode_str_or_feat, pred_shift, spannweite=0.0, mol=None, atom_idx=None, conf=None):
        """
        Berechnet die 7 monotonen Quantile fuer ein Kohlenstoffatom.
        Gibt ein Dict zurueck:
        {
          'q05': float, 'q10': float, 'q25': float, 'q50': float,
          'q75': float, 'q90': float, 'q95': float,
          'ci_90': (float, float), 'core_50': (float, float)
        }
        """
        if not self.is_ready or np.isnan(pred_shift):
            # Fallback wenn Modell nicht geladen oder NaN: Standard-Heuristik
            base_w = 2.0 if pred_shift < 60 else (4.0 if pred_shift < 150 else 5.5)
            sp_scale = 1.0 + 0.15 * max(0.0, float(spannweite) - 2.0)
            w = base_w * sp_scale
            return {
                'q05': round(pred_shift - w, 2),
                'q10': round(pred_shift - 0.78 * w, 2),
                'q25': round(pred_shift - 0.41 * w, 2),
                'q50': round(pred_shift, 2),
                'q75': round(pred_shift + 0.41 * w, 2),
                'q90': round(pred_shift + 0.78 * w, 2),
                'q95': round(pred_shift + w, 2),
                'ci_90': (round(pred_shift - w, 2), round(pred_shift + w, 2)),
                'core_50': (round(pred_shift - 0.41 * w, 2), round(pred_shift + 0.41 * w, 2))
            }
            
        f17 = None
        if mol is not None and atom_idx is not None:
            try:
                f17 = np.array(extract_atom_features_from_mol(mol, atom_idx, conf=conf), dtype=np.float32)
            except Exception:
                f17 = None
                
        if f17 is None:
            if isinstance(dcode_str_or_feat, str):
                if '@' in dcode_str_or_feat:
                    f17 = np.array(parse_dcode_string(dcode_str_or_feat), dtype=np.float32)
            elif dcode_str_or_feat is not None and len(dcode_str_or_feat) == 17:
                f17 = np.array(dcode_str_or_feat, dtype=np.float32)
                
        # Falls immer noch keine spezifischen Features gefunden werden konnten, Fallback-Heuristik verwenden
        if f17 is None or np.all(f17 == 0.0):
            base_w = 2.0 if pred_shift < 60 else (4.0 if pred_shift < 150 else 5.5)
            sp_scale = 1.0 + 0.15 * max(0.0, float(spannweite) - 2.0)
            w = base_w * sp_scale
            return {
                'q05': round(pred_shift - w, 2),
                'q10': round(pred_shift - 0.78 * w, 2),
                'q25': round(pred_shift - 0.41 * w, 2),
                'q50': round(pred_shift, 2),
                'q75': round(pred_shift + 0.41 * w, 2),
                'q90': round(pred_shift + 0.78 * w, 2),
                'q95': round(pred_shift + w, 2),
                'ci_90': (round(pred_shift - w, 2), round(pred_shift + w, 2)),
                'core_50': (round(pred_shift - 0.41 * w, 2), round(pred_shift + 0.41 * w, 2))
            }
            
        # Simuliere ridge base
        base_pred = float(np.dot(f17, self.base_ridge_coef) + self.base_ridge_intercept)
        f18 = np.append(f17, base_pred)
        
        # Normalisieren
        f18_norm = (f18 - self.feat_mean) / self.feat_std
        x_t = torch.tensor(f18_norm, dtype=torch.float32).unsqueeze(0)
        
        with torch.no_grad():
            raw_q = self.net(x_t).squeeze(0).numpy()
            
        # Residueller Versatz um den Median:
        # raw_q enthaelt [q05, q10, q25, q50, q75, q90, q95]
        q_med = raw_q[3]
        deltas = raw_q - q_med
        
        # Dynamische Skalierung ueber Spannweite:
        # Bei hoher Spannweite (Modelle uneinig) weiten sich die Konfidenzbaender
        sp_val = float(spannweite) if (spannweite != '-' and not np.isnan(spannweite)) else 0.0
        sp_scale = 1.0 + 0.12 * max(0.0, sp_val - 2.0)
        
        adj_q = pred_shift + deltas * sp_scale
        
        return {
            'q05': round(float(adj_q[0]), 2),
            'q10': round(float(adj_q[1]), 2),
            'q25': round(float(adj_q[2]), 2),
            'q50': round(float(adj_q[3]), 2),
            'q75': round(float(adj_q[4]), 2),
            'q90': round(float(adj_q[5]), 2),
            'q95': round(float(adj_q[6]), 2),
            'ci_90': (round(float(adj_q[0]), 2), round(float(adj_q[6]), 2)),
            'core_50': (round(float(adj_q[2]), 2), round(float(adj_q[4]), 2))
        }

    def evaluate_peak_fit(self, exp_val, q_dict):
        """
        Bewertet die Guete eines experimentellen Peaks gegenueber den Quantilen.
        Gibt zurueck:
        - status: 'optimal' (Gruen), 'plausible' (Gelb), 'outlier' (Rot)
        - color: Hex-Farbcode fuer UI
        - fit_percent: 0.0 - 100.0 %
        - tooltip: Erklaerender Text fuer Tabellenzelle
        """
        if exp_val is None or np.isnan(exp_val):
            return {'status': 'none', 'color': '#ffffff', 'fit_percent': 0.0, 'tooltip': 'Kein Messwert'}
            
        q05 = q_dict['q05']
        q25 = q_dict['q25']
        q50 = q_dict['q50']
        q75 = q_dict['q75']
        q95 = q_dict['q95']
        
        ci_w = max(0.8, q95 - q05)
        sigma_eff = ci_w / 3.29 # 90% Normal-Aequivalent
        
        diff = abs(exp_val - q50)
        fit_percent = float(np.clip(100.0 * np.exp(-0.5 * (diff / sigma_eff)**2), 0.1, 99.9))
        
        if q25 <= exp_val <= q75:
            status = 'optimal'
            color = '#28a745' # Kraeftiges Gruen
            tooltip = f"Optimaler Fit ({fit_percent:.1f}%): Liegt im 50%-Kern [{q25:.2f} .. {q75:.2f}]"
        elif q05 <= exp_val <= q95:
            status = 'plausible'
            color = '#ffc107' # Gelb / Bernstein
            tooltip = f"Plausibler Fit ({fit_percent:.1f}%): Im 90%-Konfidenzband [{q05:.2f} .. {q95:.2f}]"
        else:
            status = 'outlier'
            color = '#dc3545' # Rot
            direction = "unterhalb" if exp_val < q05 else "oberhalb"
            tooltip = f"Achtung: Ausreisser ({direction} 90%-CI [{q05:.2f} .. {q95:.2f}]). Pruefen auf Fehlzuordnung!"
            
        return {
            'status': status,
            'color': color,
            'fit_percent': round(fit_percent, 1),
            'tooltip': tooltip
        }

    def assign_peaks_optimal(self, exp_shifts, results_list, use_symmetry=True, mol=None, conf=None):
        """
        Fuehrt ein symmetriebewusstes Maximum-Likelihood-Matching durch.
        
        Parameter:
        - exp_shifts: Liste von Floats oder Dicts (aus parse_experimental_peaks)
        - results_list: Liste von Dicts mit Keys 'idx', 'sym_rank', 'avg', 'spannweite', 'dcode_str' etc.
        - use_symmetry: Boolean (Standard True)
        - mol: Optional RDKit-Molekuelobjekt fuer praezise Merkmalsextraktion und C-F Kopplungen
        - conf: Optional RDKit-Conformer
        
        Gibt zurueck:
        - updated_results: results_list mit 'exp', 'q_dict', 'fit_eval'
        - global_score: float (0 - 100 %)
        """
        if not exp_shifts or not results_list:
            return results_list, 0.0
            
        # Standardisiere exp_shifts auf Liste von Peak-Objekten
        parsed_peaks = parse_experimental_peaks(exp_shifts)
        if not parsed_peaks:
            return results_list, 0.0
            
        # Berechne Bindungsabstaende zu Fluor-Atomen im Molekuel (falls vorhanden)
        f_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == 'F'] if mol is not None else []
        
        # 1. Berechne Quantile fuer alle Atome
        for res in results_list:
            dcode_info = res.get('dcode_str', '')
            pred_shift = res.get('avg', np.nan)
            sp = res.get('spannweite', 0.0)
            a_idx = res.get('idx', None)
            res['q_dict'] = self.predict_atom_quantiles(
                dcode_info, pred_shift, spannweite=sp,
                mol=mol, atom_idx=a_idx, conf=conf
            )
            res['ci_str'] = f"[{res['q_dict']['q05']:.2f} - {res['q_dict']['q95']:.2f}]"
            
            # C-F Distanz fuer dieses Atom
            if f_atoms and a_idx is not None and mol is not None:
                min_d = 999
                for f_idx in f_atoms:
                    p = Chem.GetShortestPath(mol, a_idx, f_idx)
                    if p:
                        min_d = min(min_d, len(p) - 1)
                res['cf_dist'] = min_d if min_d < 999 else None
            else:
                res['cf_dist'] = None
            
        unique_ranks = sorted(list(set([r['sym_rank'] for r in results_list])))
        
        # Stufe A: Symmetriegruppenbasiertes Matching
        if use_symmetry and len(parsed_peaks) <= len(unique_ranks):
            # Aggregiere Quantile & CF-Distanz pro Symmetriegruppe
            group_data = []
            for r in unique_ranks:
                atoms_in_group = [res for res in results_list if res['sym_rank'] == r]
                avg_pred = np.mean([a['avg'] for a in atoms_in_group if not np.isnan(a['avg'])])
                # Gemittelte Quantile der Gruppe
                g_q = {
                    'q05': np.mean([a['q_dict']['q05'] for a in atoms_in_group]),
                    'q25': np.mean([a['q_dict']['q25'] for a in atoms_in_group]),
                    'q50': np.mean([a['q_dict']['q50'] for a in atoms_in_group]),
                    'q75': np.mean([a['q_dict']['q75'] for a in atoms_in_group]),
                    'q95': np.mean([a['q_dict']['q95'] for a in atoms_in_group]),
                }
                # Min CF-Distanz in Gruppe
                dists = [a['cf_dist'] for a in atoms_in_group if a['cf_dist'] is not None]
                g_dist = min(dists) if dists else None
                group_data.append({'rank': r, 'avg_pred': avg_pred, 'q_dict': g_q, 'cf_dist': g_dist})
                
            n_groups = len(group_data)
            n_exp = len(parsed_peaks)
            
            # Kostenmatrix C (n_groups x n_exp)
            cost_matrix = np.zeros((n_groups, n_exp), dtype=np.float64)
            for i, g in enumerate(group_data):
                q = g['q_dict']
                ci_w = max(0.8, q['q95'] - q['q05'])
                sigma = ci_w / 3.29
                g_cf_dist = g['cf_dist']
                for j, p_item in enumerate(parsed_peaks):
                    e_val = p_item['shift']
                    diff = abs(e_val - q['q50'])
                    # Robuste Negativ-Log-Likelihood
                    if q['q25'] <= e_val <= q['q75']:
                        cost = (diff / sigma)**2
                    elif q['q05'] <= e_val <= q['q95']:
                        cost = 1.0 + (diff / sigma)**2
                    else:
                        out_dist = min(abs(e_val - q['q05']), abs(e_val - q['q95']))
                        cost = 4.0 + 3.0 * (out_dist / ci_w)
                        
                    # Beruecksichtigung der C-F Kopplung
                    cost += compute_cf_coupling_cost(p_item, g_cf_dist)
                    cost_matrix[i, j] = cost
                    
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            rank_to_peak = {}
            for r_idx, c_idx in zip(row_ind, col_ind):
                rank_to_peak[group_data[r_idx]['rank']] = parsed_peaks[c_idx]
                
            # Zuweisung an Atome
            matched_fits = []
            for res in results_list:
                assigned_peak = rank_to_peak.get(res['sym_rank'], None)
                if assigned_peak is not None:
                    res['exp'] = assigned_peak['display']
                    res['exp_float'] = assigned_peak['shift']
                    res['fit_eval'] = self.evaluate_fit(assigned_peak['shift'], res['q_dict']) if hasattr(self, 'evaluate_fit') else self.evaluate_peak_fit(assigned_peak['shift'], res['q_dict'])
                    matched_fits.append(res['fit_eval']['fit_percent'])
                else:
                    res['exp'] = ""
                    res['exp_float'] = np.nan
                    res['fit_eval'] = {'status': 'none', 'color': '#ffffff', 'fit_percent': 0.0, 'tooltip': '-'}
                    
            global_score = float(np.mean(matched_fits)) if matched_fits else 0.0
            return results_list, global_score

        # Stufe B: 1-to-1 Matching Fallback
        else:
            n_atoms = len(results_list)
            n_exp = len(parsed_peaks)
            cost_matrix = np.zeros((n_atoms, n_exp), dtype=np.float64)
            for i, res in enumerate(results_list):
                q = res['q_dict']
                ci_w = max(0.8, q['q95'] - q['q05'])
                sigma = ci_w / 3.29
                atom_cf_dist = res.get('cf_dist', None)
                for j, p_item in enumerate(parsed_peaks):
                    e_val = p_item['shift']
                    diff = abs(e_val - q['q50'])
                    if q['q25'] <= e_val <= q['q75']:
                        cost = (diff / sigma)**2
                    elif q['q05'] <= e_val <= q['q95']:
                        cost = 1.0 + (diff / sigma)**2
                    else:
                        out_dist = min(abs(e_val - q['q05']), abs(e_val - q['q95']))
                        cost = 4.0 + 3.0 * (out_dist / ci_w)
                        
                    # Beruecksichtigung der C-F Kopplung
                    cost += compute_cf_coupling_cost(p_item, atom_cf_dist)
                    cost_matrix[i, j] = cost
                    
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            atom_to_peak = {r: parsed_peaks[c] for r, c in zip(row_ind, col_ind)}
            
            matched_fits = []
            for i, res in enumerate(results_list):
                if i in atom_to_peak:
                    p_obj = atom_to_peak[i]
                    res['exp'] = p_obj['display']
                    res['exp_float'] = p_obj['shift']
                    res['fit_eval'] = self.evaluate_peak_fit(p_obj['shift'], res['q_dict'])
                    matched_fits.append(res['fit_eval']['fit_percent'])
                else:
                    res['exp'] = ""
                    res['exp_float'] = np.nan
                    res['fit_eval'] = {'status': 'none', 'color': '#ffffff', 'fit_percent': 0.0, 'tooltip': '-'}
                    
            global_score = float(np.mean(matched_fits)) if matched_fits else 0.0
            return results_list, global_score
