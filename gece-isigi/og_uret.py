#!/usr/bin/env python3
"""index.html'deki başlık ve haritadan og.png (1200x630) ile apple-touch-icon.png üretir.

Önce uret.py çalışmalı.  pip install playwright && playwright install chromium
Sistemdeki Chrome için: CHROME=/usr/bin/google-chrome python og_uret.py
"""
import json, os, re
from pathlib import Path
from playwright.sync_api import sync_playwright

KOK = Path(__file__).resolve().parent
s = (KOK / "index.html").read_text("utf-8")
baslik = re.search(r"<h1>(.*?)</h1>", s, re.S)[1]
harita = re.search(r'<div class="scroll">(<svg.*?</svg>)', s, re.S)[1]
sonuc = json.loads((KOK / "sonuclar.json").read_text("utf-8"))["alanlar"].values()
saglam = [a["ad"] for a in sonuc if a.get("p_holm", 1) < 0.05 and a["ga"][1] < 0]  # yalnızca sağlam düşüşler etiketlenir
harita = re.sub(r"<text.*?</text>", lambda m: m[0] if any(f">{a} " in m[0] for a in saglam) else "", harita, flags=re.S)
harita = re.sub(r'<path d="[^"]*" stroke="#(8A9096|111)"[^>]*/>', "", harita)  # etiket çizgileri ve ölçek
for a, b in {'<rect width="1000" height="388" fill="#fff"/>': "", "#ECEEF0": "#252A33", "#F6F7F8": "#171B22", "#B9BFC5": "#3C434E",
             "#C2570C": "#F08A3C", "#2B5C8A": "#6FB1EA", "#6F757B": "#9AA1AA", 'fill-opacity="0.32"': 'fill-opacity="0.5"'}.items():
    harita = harita.replace(a, b)
html = f"""<meta charset="utf-8"><style>*{{box-sizing:border-box}}body{{margin:0;width:1200px;height:630px;background:#0B0D11;color:#fff;
font-family:"Source Sans 3","Noto Sans","DejaVu Sans",Arial,sans-serif;overflow:hidden;position:relative}}h1{{font-size:62px;line-height:1.08;margin:0;padding:48px 56px 0;max-width:1150px;text-wrap:balance}}
svg{{position:absolute;left:0;bottom:0;width:1200px;height:auto}}p{{position:absolute;left:56px;right:56px;bottom:28px;margin:0;font-size:28px;z-index:1;display:flex;justify-content:space-between}}
svg .h{{font-size:24px;transform:translate(-62px,-6px);font-weight:600;fill:#fff}}b{{font-weight:600}}i{{font-style:normal;margin-left:28px}}</style><h1>{baslik}</h1>{harita}
<p><b>Kuzey Kıbrıs'ta gece ışığı, uydu ölçümü</b><span><i style="color:#6FB1EA">■ azaldı</i><i style="color:#F08A3C">■ arttı</i><i style="color:#B4BAC2">■ belirsiz</i></span></p>"""
with sync_playwright() as p:
    t = p.chromium.launch(executable_path=os.environ.get("CHROME"), args=["--no-sandbox"])
    g = t.new_page(viewport={"width": 1200, "height": 630})
    g.set_content(html)
    g.screenshot(path=KOK / "og.png")
    g.set_viewport_size({"width": 180, "height": 180})
    g.set_content('<style>body{margin:0;background:#0B0D11}svg{display:block;width:180px}</style>' + (KOK / "favicon.svg").read_text("utf-8"))
    g.screenshot(path=KOK / "apple-touch-icon.png")
    t.close()
print("Tamam: og.png, apple-touch-icon.png")
