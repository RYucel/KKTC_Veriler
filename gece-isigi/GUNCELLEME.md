# Güncelleme kılavuzu (insan veya LLM için)

Rapor: `index.html`. **Elle düzenlemeyin**, `uret.py` her çalıştığında üzerine yazar.

| Dosya | Görev | Elle değişir mi? |
|---|---|---|
| `veri/aylik.csv` | `alan,yil,ay,toplam`: alandaki piksel radyanslarının toplamı (nW/cm²·sr) | Evet |
| `veri/yillik_ocak_ekim.csv` | Aylık serisi depoda olmayan yılların Ocak–Ekim ortalaması | Yalnızca düzeltme için |
| `veri/alanlar.geojson` | 20 ölçüm alanı: sınır, ad, grup, harita etiketi | Alan eklerken |
| `veri/sinirlar.json` | Harita altlığı (Natural Earth, kamu malı) | Hayır |
| `sablon.html` | Sayfanın düzyazısı ve tasarımı | Evet |
| `uret.py` | İstatistik, harita, grafik ve tabloyu üretir | Yöntem değişirse |
| `og_uret.py` | `og.png` (paylaşım görseli) ve `apple-touch-icon.png` üretir | Tasarım değişirse |
| `favicon.svg` | Sekme simgesi | Tasarım değişirse |
| `sonuclar.json` | Düzyazıyı denetlemek için hesaplanan sayılar | Hayır, üretilir |

## Adımlar

1. Yeni ayları `veri/aylik.csv` dosyasına ekleyin (aşağıya bakın). Bir ay ancak **bütün** alanlarda varsa kullanılır.
2. Çalıştırın: `pip install numpy && python uret.py`.
3. `sonuclar.json` ile `sablon.html` içindeki düzyazıyı karşılaştırın. Başlık, giriş, bölüm başlıkları, yüzdeler, yıllar ve tarihler **elle yazılmıştır**, kendiliğinden değişmez.
4. `sablon.html` dosyasını düzeltip `uret.py` betiğini yeniden çalıştırın. `index.html` sayfasını tarayıcıda açıp haritadaki etiketlere bakın.
5. Başlık değiştiyse `sablon.html` içindeki `og:title` etiketini de değiştirin, sonra `og_uret.py` betiğini çalıştırın. Görsel başlığı ve haritayı `index.html` sayfasından alır.
6. Hepsini birlikte commit edin. `main` dalına giren sürüm GitHub Pages'te yayımlanır.

## Yeni veri nasıl alınır?

Kaynak: https://www.lightpollutionmap.info → Overlay: **VIIRS** → Tools → **Area (polygon) information**.

1. Alanın çokgenini tek başına bir `.geojson` dosyası yapıp araçtaki yükleme simgesiyle yükleyin.
2. Açılan kutuda **Monthly data** kutusunu işaretleyin. **Sum** serisi gerekir, Mean değil.
3. Grafikteki noktaların değerleri tarayıcı konsolundan okunabilir. Noktalar DOM'da iki kez bulunur, ilk yarısı yeterlidir:

```js
const p=[...document.querySelectorAll('.ct-point1')].map(q=>q.getAttribute('ct:value').split(',').map(Number));
p.slice(0,p.length/2).map(([t,v])=>{const d=new Date(t);return [d.getUTCFullYear(),d.getUTCMonth()+1,v.toFixed(1)].join(',')}).join('\n')
```

Sitenin iç API'sini doğrudan taramayın, arayüzü kullanın. Site 2012'den bugüne bütün seriyi verdiği için en sağlamı her alanın **tam serisini** yazmaktır. `aylik.csv` şu an yalnızca Ocak–Ekim 2025 ve 2026'yı içerir. Kasım veya Aralık eklenirse ay penceresi genişler ve betik 2012'den bu yana bütün ayları ister.

## Yorumlama kuralları

- Bir yol için "karardı" demek için hem %95 güven aralığı sıfırın altında **hem de** `p_holm` < 0,05 olmalı. Haritadaki mavi renk yalnızca güven aralığına bakar.
- `sira`/`gecmis`: değişim geçmiş yıllara göre olağan dışı mı? Düşüşü anlatırken bunu da yazın.
- VIIRS lamba sayamaz, arıza oranı veremez, reklam tabelasını sokak lambasından ayıramaz.
- LED dönüşümü kararma gibi görünebilir. Bir neden, belge olmadan kesin yazılmaz.
- Yeni dış bilgi eklerken bağlantısını da verin. Kaynağı olmayan sayı eklemeyin.
- Yeni bir koridor çizince önce haritada doğru yere düştüğünü denetleyin. İlk sürümde Gönyeli–Alayköy yanlış konumda ölçülmüş, −%28 sanılan değişim doğru konumda +%7 çıkmıştı.

## Bilinen eksikler

- Kasım–Aralık 2026 verisi yok. Sitenin VIIRS katmanının tam ürün sürümü bilinmiyor.
- Yol koridorları ile bazı yerleşim alanları kısmen örtüşür, bu yüzden alanlar birbiriyle toplanmamalıdır.
- Değirmenlik–Dörtyol kesiminde yakın zamanda LED takılıp takılmadığı doğrulanmadı.
