import re
import bisect
import pandas as pd
import statistics

# siehe auch https://docs.python.org/3/library/statistics.html
# Two-Tier Fallback-Architektur (v3):
#   Tier 1: DCode_Ring (r3..r7 / n, stereo-normalisiert 'No') mit Exact-Match-First + Prefix-Fallback
#   Tier 2: DCode (generisch r/n) mit Exact-Match-First + Prefix-Fallback (erhält 100% Coverage)
# Nutzt einen einmalig pro DataFrame gecachten sortierten Bisect-Index für < 1 ms Lookups.

_CHIRAL_RE = re.compile(r'(CC|CW)(?=@|#|$)')
_INDEX_CACHE = {}  # id(dataframe) -> {'ring': (keys, shifts, dbids) or None, 'gen': (keys, shifts, dbids)}


def trimmed_mean(data, trim_percent=0.1):
    """Berechnet den beidseitig getrimmten Mittelwert."""
    sorted_data = sorted(data)
    trim_count = int(len(sorted_data) * trim_percent)
    trimmed_data = sorted_data[trim_count:-trim_count] if trim_count > 0 else sorted_data
    return sum(trimmed_data) / len(trimmed_data) if trimmed_data else -999.0


def _build_sorted_index(series_code, series_shift, series_dbid, normalize_chiral=False):
    entries = []
    for c, s, d in zip(series_code, series_shift, series_dbid):
        if not isinstance(c, str):
            continue
        cs = c.strip()
        if not cs:
            continue
        try:
            sf = float(s)
        except Exception:
            continue
        if normalize_chiral:
            cs = _CHIRAL_RE.sub('No', cs)
        entries.append((cs, sf, str(d).strip()))
    if not entries:
        return None
    entries.sort(key=lambda x: x[0])
    return (
        [e[0] for e in entries],
        [e[1] for e in entries],
        [e[2] for e in entries],
    )


def _get_or_build_indices(dataframe):
    key = (id(dataframe), len(dataframe), tuple(dataframe.columns))
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached

    dbids = dataframe['Database_ID'] if 'Database_ID' in dataframe.columns else [''] * len(dataframe)
    gen_idx = _build_sorted_index(dataframe['DCode'], dataframe['Shift'], dbids, normalize_chiral=False)
    ring_idx = None
    if 'DCode_Ring' in dataframe.columns:
        ring_idx = _build_sorted_index(dataframe['DCode_Ring'], dataframe['Shift'], dbids, normalize_chiral=True)

    res = {'ring': ring_idx, 'gen': gen_idx}
    # Keep cache bounded
    if len(_INDEX_CACHE) > 16:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = res
    return res


def _lookup_tier(idx_tuple, code, dbid_str, min_hashes):
    """Exact-Match-First + rekursiver Prefix-Fallback via Bisect."""
    if idx_tuple is None or not code:
        return [], 0

    keys, shifts, dbids = idx_tuple
    such = code.strip()
    if not such:
        return [], 0

    excl = dbid_str if dbid_str and dbid_str != '0' else None

    # 1. Exact-Match-First
    lo = bisect.bisect_left(keys, such)
    hi = bisect.bisect_right(keys, such, lo)
    if hi > lo:
        vals = [shifts[i] for i in range(lo, hi) if excl is None or dbids[i] != excl]
        if vals:
            return vals, 0

    # 2. Rekursiver Prefix-Fallback (inkl. vollem Präfix vor erstem Trimmen!)
    kuerz = 0
    while such.count('#') >= min_hashes:
        hi_key = such[:-1] + chr(ord(such[-1]) + 1)
        lo = bisect.bisect_left(keys, such)
        hi = bisect.bisect_left(keys, hi_key, lo)
        if hi > lo:
            vals = [shifts[i] for i in range(lo, hi) if excl is None or dbids[i] != excl]
            if vals:
                return vals, kuerz
        last_hash = such.rfind('#')
        if last_hash != -1:
            such = such[:last_hash]
            kuerz += 1
        else:
            break

    return [], kuerz


def calcshift(dataframe, suchstring, index, dbid=0, min_hashes=3, suchstring_ring=None):
    """
    Berechnet die chemische Verschiebung mittels Two-Tier-Fallback:
      - Tier 1: Ringgrößen-Code (`suchstring_ring` gegen Spalte `DCode_Ring`, stereo-normalisiert `No`)
      - Tier 2: Generischer Code (`suchstring` gegen Spalte `DCode`) bei 0 Treffern in Tier 1
    Rückgabe (100% abwärtskompatibel): (calcshift, treffer, kuerz, spannweite, standardabweichung)
    """
    indices = _get_or_build_indices(dataframe)
    dbid_str = str(dbid).strip() if dbid else '0'

    wert_list = []
    kuerz = 0

    # Tier 1: Ringgröße (r3..r7)
    if suchstring_ring and indices['ring'] is not None:
        ring_query = _CHIRAL_RE.sub('No', str(suchstring_ring).strip())
        wert_list, kuerz = _lookup_tier(indices['ring'], ring_query, dbid_str, min_hashes)

    # Tier 2: Generischer Fallback (r/n)
    if not wert_list and suchstring and indices['gen'] is not None:
        wert_list, kuerz = _lookup_tier(indices['gen'], str(suchstring).strip(), dbid_str, min_hashes)

    treffer = len(wert_list)
    standardabweichung = 999
    spannweite = -999

    if treffer > 0:
        vals = list(wert_list)
        if len(vals) > 50:
            mean_v = sum(vals) / len(vals)
            std_v = statistics.stdev(vals) if len(vals) >= 2 else 0.0
            if std_v > 1e-9:
                cleaned = [v for v in vals if abs((v - mean_v) / std_v) <= 3.0]
                if len(cleaned) >= 2:
                    vals = cleaned

        if len(vals) < 2:
            median_wert = vals[0]
            standardabweichung = 999
            spannweite = -999
        else:
            standardabweichung = statistics.stdev(vals)
            spannweite = max(vals) - min(vals)
            if len(wert_list) > 50 and spannweite > 10:
                median_wert = trimmed_mean(vals, 0.1)
            else:
                median_wert = statistics.median(vals)
    else:
        median_wert = -999
        spannweite = -999
        standardabweichung = 999

    return median_wert, treffer, kuerz, spannweite, standardabweichung
