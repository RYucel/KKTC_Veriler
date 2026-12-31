#!/usr/bin/env python3
"""Gece ışığı raporunu üretir: veri/ + sablon.html -> index.html + sonuclar.json

Kullanım:  pip install numpy  &&  python uret.py
Sayılar ve grafikler veriden gelir. sablon.html içindeki DÜZYAZI elle yazılmıştır;
veri değişince sonuclar.json ile karşılaştırılıp güncellenmelidir (bkz. GUNCELLEME.md).
"""
import csv, itertools, json, math
from collections import defaultdict
from pathlib import Path

import numpy as np

KOK = Path(__file__).resolve().parent
VERI = KOK / "veri"
MAVI, TURUNCU, GRI = "#2B5C8A", "#C2570C", "#6F757B"

# ---------- veri ----------
alanlar = {f["properties"]["alan"]: f for f in json.loads((VERI / "alanlar.geojson").read_text("utf-8"))["features"]}
ad = {k: f["properties"]["ad"] for k, f in alanlar.items()}
grup = defaultdict(list)
for k, f in alanlar.items():
    grup[f["properties"]["grup"]].append(k)
yollar = grup["yol"]

aylik = defaultdict(dict)
for r in csv.DictReader((VERI / "aylik.csv").open(encoding="utf-8")):
    aylik[r["alan"]][int(r["yil"]), int(r["ay"])] = float(r["toplam"])
yedek = defaultdict(dict)  # aylık serisi eksik yıllar için Ocak–Ekim ortalamaları
for r in csv.DictReader((VERI / "yillik_ocak_ekim.csv").open(encoding="utf-8")):
    yedek[r["alan"]][int(r["yil"])] = float(r["ortalama"])

SON = max(y for s in aylik.values() for y, _ in s)
ONCE = SON - 1
AYLAR = [m for m in range(1, 13) if all((y, m) in s for s in aylik.values() for y in (ONCE, SON))]
assert len(AYLAR) >= 6, "Son iki yılda en az 6 ortak ay gerekli"
YILLAR = list(range(2012, SON + 1))


def yil_ort(k, y):
    if all((y, m) in aylik[k] for m in AYLAR):
        return float(np.mean([aylik[k][y, m] for m in AYLAR]))
    if AYLAR == list(range(1, 11)) and y in yedek[k]:
        return yedek[k][y]
    raise SystemExit(f"{k} {y}: aylik.csv eksik. Ay penceresi değiştiyse 2012'den bu yana tüm aylar gerekir.")


J = {k: np.array([yil_ort(k, y) for y in YILLAR]) for k in alanlar}
i = YILLAR.index

# ---------- istatistik ----------
rng = np.random.default_rng(20261231)
isaret = np.array(list(itertools.product([1, -1], repeat=len(AYLAR))))
yuzde = lambda v: (math.exp(v) - 1) * 100


def isaret_testi(d):
    return float((np.abs((isaret * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def blok_ga(d, b=3, B=20000):
    n = len(d)
    bas = rng.integers(0, n, (B, math.ceil(n / b)))
    idx = ((bas[:, :, None] + np.arange(b)) % n).reshape(B, -1)[:, :n]
    return [yuzde(v) for v in np.percentile(d[idx].mean(1), [2.5, 97.5])]


fark = {k: np.log([aylik[k][SON, m] / aylik[k][ONCE, m] for m in AYLAR]) for k in alanlar if k != "Z"}
S = {}
for k, d in fark.items():
    h = np.diff(np.log(J[k][i(2013):]))  # 2012 verisi eksik/gürültülü, geçmiş 2013'ten başlar
    S[k] = dict(ad=ad[k], degisim=yuzde(d.mean()), ga=blok_ga(d), p=isaret_testi(d), kararan_ay=int((d < 0).sum()),
                sira=int((h[:-1] <= h[-1]).sum()), gecmis=len(h) - 1, koylere_gore=yuzde((d - fark["K"]).mean()))
m_ = 0
for n, k in enumerate(sorted(yollar, key=lambda k: S[k]["p"])):
    m_ = max(m_, min(1, S[k]["p"] * (len(yollar) - n)))
    S[k]["p_holm"] = m_

oran = lambda v, a, b: float((v[i(b)] / v[i(a)] - 1) * 100)
topla = lambda ks: np.sum([J[k] for k in ks], 0)
sehirler = {}
for k in grup["merkez"]:
    s = alanlar[k]["properties"]["sehir"]
    c = topla([q for q in grup["ceper"] if alanlar[q]["properties"]["sehir"] == s])
    sehirler[s] = (J[k], c)


def sehir_ozet(m, c):
    dm, dc = m[i(ONCE)] - m[i(2013)], c[i(ONCE)] - c[i(2013)]
    return {f"merkez_2013_{ONCE}": oran(m, 2013, ONCE), f"ceper_2013_{ONCE}": oran(c, 2013, ONCE),
            "artista_ceper_payi": float(dc / (dm + dc) * 100), f"merkez_{ONCE}_{SON}": oran(m, ONCE, SON), f"ceper_{ONCE}_{SON}": oran(c, ONCE, SON)}


ozet = dict(son_ay=f"{SON}-{AYLAR[-1]:02d}", karsilastirilan_aylar=AYLAR, alanlar=S,
            sehirler={s: sehir_ozet(*v) for s, v in sehirler.items()} | {"toplam": sehir_ozet(topla(grup["merkez"]), topla(grup["ceper"]))},
            yol_uzun_donem={ad[k]: dict(zirve=YILLAR[int(J[k].argmax())], dip=YILLAR[int(J[k][3:].argmin()) + 3],
                                         zirveden_dibe=float((J[k][3:].min() / J[k].max() - 1) * 100),
                                         son_yil_zirveye_gore=float((J[k][-1] / J[k].max() - 1) * 100)) for k in yollar},
            uzun_donem_2013_once={ad[k]: oran(J[k], 2013, ONCE) for k in S})
yuvarla = lambda o: {a: yuvarla(b) for a, b in o.items()} if isinstance(o, dict) else [yuvarla(x) for x in o] if isinstance(o, list) else round(o, 4 if isinstance(o, float) and abs(o) < 1 else 1) if isinstance(o, float) else o
(KOK / "sonuclar.json").write_text(json.dumps(yuvarla(ozet), ensure_ascii=False, indent=1) + "\n", "utf-8")


# ---------- görseller ----------
def pct(v):
    v = round(v)
    return ("+" if v > 0 else "−" if v < 0 else "") + ("\u2060" if v else "") + f"%{abs(v)}"


def renk(k):
    return TURUNCU if S[k]["ga"][0] > 0 else MAVI if S[k]["ga"][1] < 0 else GRI


W, x0, x1, y0, y1 = 1000, 32.93, 34.13, 35.045, 35.425
kx = W / (x1 - x0)
ky = kx / math.cos(math.radians(35.2))
H = round((y1 - y0) * ky)
X, Y = lambda l: (l - x0) * kx, lambda b: (y1 - b) * ky
yol_d = lambda p: "M" + "L".join(f"{X(a):.1f} {Y(b):.1f}" for a, b in p) + "Z"
harita = "".join(f'<path d="{"".join(map(yol_d, u["halkalar"]))}" fill="{"#ECEEF0" if u["ad"].startswith("N") else "#F6F7F8"}" stroke="#B9BFC5" stroke-width="1"/>'
                 for u in json.loads((VERI / "sinirlar.json").read_text("utf-8")))
etk = [k for k in alanlar if "etiket" in alanlar[k]["properties"]]
for k in etk:
    harita += f'<path d="{yol_d(alanlar[k]["geometry"]["coordinates"][0][:-1])}" fill="{renk(k)}" fill-opacity="{.8 if k in yollar else .32}" stroke="{renk(k)}" stroke-width="1"/>'
for k in etk:
    a, b, c, d, _ = alanlar[k]["properties"]["etiket"]
    harita += f'<path d="M{X(a):.0f} {Y(b):.0f}L{X(c):.0f} {Y(d) - 4 if d < b else Y(d) + 2:.0f}" stroke="#8A9096" stroke-width=".8"/>'
for k in etk:
    _, _, c, d, yasla = alanlar[k]["properties"]["etiket"]
    harita += f'<text x="{X(c):.0f}" y="{Y(d) + 5:.0f}" text-anchor="{yasla}" class="h">{ad[k]} <tspan font-weight="700" fill="{renk(k)}">{pct(S[k]["degisim"])}</tspan></text>'
km = 10 / 111.32 / math.cos(math.radians(35.2)) * kx
harita += f'<path d="M20 {H - 22}h{km:.0f}" stroke="#111" stroke-width="2"/><text x="20" y="{H - 30}">10 km</text>'
MAP = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Ölçüm alanlarının haritası ve {ONCE} ile {SON} arasındaki değişim"><rect width="{W}" height="{H}" fill="#fff"/>{harita}</svg>'

yer = lambda v: (min(max(v, -40), 30) + 40) / 70 * 100


def satir(k):
    (a, b), c = S[k]["ga"], renk(k)
    return (f'<div class="f"><span>{ad[k]}</span><span class="tr"><i class="z"></i><i style="left:{yer(a):.1f}%;width:{yer(b) - yer(a):.1f}%;height:3px;top:11px;background:{c}"></i>'
            f'<i style="left:calc({yer(S[k]["degisim"]):.1f}% - 5px);width:10px;height:10px;top:7px;border-radius:50%;background:{c}"></i></span><b style="color:{c}">{pct(S[k]["degisim"])}</b></div>')


sira = sorted(yollar, key=lambda k: S[k]["degisim"])
FOR = ("<h3>Yol koridorları</h3>" + "".join(map(satir, sira)) + "<h3>Kontrol</h3>" + satir("K") + '<div class="f ax"><span></span><span class="tr">'
       + "".join(f'<em style="left:{yer(v):.1f}%">{pct(v) if v else 0}</em>' for v in (-40, -20, 0, 20)) + "</span><b></b></div>")


def mini(seriler, baslik, ust, cizgiler):
    w, h, sol, sag, tp, alt = 300, 170, 34, 10, 12, 24
    XX = lambda y: sol + (y - 2012) / (SON - 2012) * (w - sol - sag)
    YY = lambda v: h - alt - v / ust * (h - alt - tp)
    s = "".join(f'<path d="M{sol} {YY(v):.1f}H{w - sag}" stroke="#D8DCE0"/><text x="{sol - 5}" y="{YY(v) + 4:.1f}" text-anchor="end">{v}</text>' for v in cizgiler)
    s += "".join(f'<text x="{XX(y):.1f}" y="{h - 6}" text-anchor="{"end" if y == SON else "middle"}">{y}</text>' for y in (2012, 2016, 2020, SON))
    for ys, vs, c, kal, isim, (ly, lv, an) in seriler:
        s += '<path d="M' + "L".join(f"{XX(y):.1f} {YY(v):.1f}" for y, v in zip(ys, vs)) + f'" fill="none" stroke="{c}" stroke-width="{kal}" stroke-linejoin="round"/><circle cx="{XX(ys[-1]):.1f}" cy="{YY(vs[-1]):.1f}" r="4" fill="{c}"/>'
        if isim:
            s += f'<text x="{XX(ly):.1f}" y="{YY(lv):.1f}" text-anchor="{an}" class="h" font-weight="600">{isim}</text>'
    return f'<figure><figcaption>{baslik}</figcaption><svg viewBox="0 0 {w} {h}" role="img" aria-label="{baslik}">{s}</svg></figure>'


RM = "".join(mini([(YILLAR, J[k] / J[k].max() * 100, "#111", 2, "", (2012, 0, "start"))], ad[k], 110, (0, 50, 100)) for k in ("M0", "M", "M2", "G2", "G", "B", "D"))
yazi = {"Lefkoşa (kuzey)": ((2015, 118, "start"), (2015, 55, "start")), "Girne": ((2021.6, 52, "start"), (2016, 150, "middle")), "Mağusa–İskele": ((2019, 62, "middle"), (2019, 128, "middle"))}
endeks = {s: (m[1:] / m[1] * 100, c[1:] / c[1] * 100) for s, (m, c) in sehirler.items()}
ust = max(220, max(v.max() for p in endeks.values() for v in p) * 1.08)
CM = "".join(mini([(YILLAR[1:], m, GRI, 2, "merkez", yazi[s][0]), (YILLAR[1:], c, TURUNCU, 2.8, "çeper", yazi[s][1])], s, ust, (0, 100, 200)) for s, (m, c) in endeks.items())
pf = lambda p: "<0,01" if p < .01 else f"{p:.2f}".replace(".", ",")
TB = "".join(f'<tr><td class="name">{ad[k]}</td><td>{pct(S[k]["degisim"])}</td><td>{pct(S[k]["ga"][0])} … {pct(S[k]["ga"][1])}</td><td>{pf(S[k]["p_holm"]).replace("<", "&lt;")}</td>'
             f'<td>{S[k]["kararan_ay"]}/{len(AYLAR)}</td><td>{S[k]["sira"]}/{S[k]["gecmis"]}</td><td>{pct(S[k]["koylere_gore"])}</td></tr>' for k in sira)
DT = '<tr><th class="name">Alan</th>' + "".join(f"<th>{y}</th>" for y in YILLAR) + "</tr>" + "".join(f'<tr><td class="name">{ad[k]}</td>' + "".join(f"<td>{v:.0f}</td>" for v in J[k]) + "</tr>" for k in J)
CO = "\n".join(f'{ad[k]}: ' + ";".join(f"{a} {b}" for a, b in f["geometry"]["coordinates"][0][:-1]) for k, f in alanlar.items())

sayfa = (KOK / "sablon.html").read_text("utf-8")
for a, v in dict(MAP=MAP, FOR=FOR, RM=RM, CM=CM, TB=TB, DT=DT, CO=CO).items():
    assert sayfa.count(f"%%{a}%%") == 1, f"sablon.html içinde %%{a}%% tam bir kez olmalı"
    sayfa = sayfa.replace(f"%%{a}%%", v)
(KOK / "index.html").write_text(sayfa.replace("−%", "−\u2060%").replace("+%", "+\u2060%"), "utf-8")
print(f"Tamam: {ONCE}→{SON}, aylar {AYLAR[0]}–{AYLAR[-1]}")
for k in sira:
    print(f'  {ad[k]:24s} {S[k]["degisim"]:+6.1f}%  GA [{S[k]["ga"][0]:+.1f}, {S[k]["ga"][1]:+.1f}]  p(Holm) {S[k]["p_holm"]:.3f}')
