# Training sites: 20 paddocks in Guanacaste

Owner: Subject Lead (Fabián). Output: `config/paddocks.geojson` with 20 paddocks.

## Why Guanacaste only, and what that means

All 20 sites are in the Chorotega region. Chorotega holds 25% of the national herd ([MAG 2019](https://globalresearchalliance.org/wp-content/uploads/2019/07/Costa-Rica-la-ruta-hacia-descarbonozación-de-la-ganadería-2013-2018.pdf)). The Pacific slope has a dry season from December to March, with April as a transition month, and rains from May to October ([IMN](https://www.imn.ac.cr/documents/10179/31165/clima-regiones-climat.pdf/cb3b55c3-f358-495a-b66c-90e677e35f57)).

**Limitation to state in the presentation:** the model is trained only on Guanacaste paddocks. It has not seen the Caribbean or the Northern Zone, which have no marked dry season.

## How to draw each paddock (about 3 minutes each)

1. Run `python scripts/serve.py` and open http://localhost:8000. Choose **Basic · draw on the map** and turn on **Satellite**.
2. Tap the corners of the paddock. Use **Undo point** for a wrong corner, or **Cancel** (Esc) to start over.
3. Tap **Done**, then **✎ Rename** with a neutral code such as `GTE-01`, `GTE-02`, and so on.
4. When all 20 are drawn, tap **Export GeoJSON**. Save the file as `config/paddocks.geojson`.
5. Run `python scripts/check_phases.py`. Phase 2 must print PASS.

## What makes a good site

| Check | Why |
| --- | --- |
| 1 to 5 ha, a single paddock | At least about 100 Sentinel-2 pixels (10 m); the code rejects anything under 0.1 ha |
| Only grass inside the polygon; leave out trees, buildings, roads, water and corrals | Mixed pixels distort greenness |
| Leave about 10 m from fences and roads | Edge pixels mix with what is outside |
| Not sugarcane, rice or melon | Those look green but are not pasture; Chorotega has the largest share of agro-industrial harvested area, led by sugarcane ([El Financiero](https://www.elfinancierocr.com/economia-y-politica/28-de-fincas-agricolas-en-costa-rica-se-dedican-a-la-agroindustria/ICHUMW7KKRFR5IRFVPVOF3AQZI/story)) |
| A mix: irrigated and rain-fed, near rivers and on dry hills, flat and sloped | The model needs to see all situations: dry, green, recovering |
| Spread across cantons (Liberia, Cañas, Bagaces, Nicoya, Santa Cruz, Carrillo, Upala, ...) | Avoids 20 copies of the same weather |

## Privacy

Do not store owner names, farm names or addresses. Use only codes (`GTE-01`) and the polygon. If a site is a known private farm, keep the link between code and farm outside the repository.

## After the sites are in

`python -m pasturealert refresh` collects the current record for every paddock. Training needs several dates per paddock, covering the dry and the rainy season. The history script (next step) collects them.
