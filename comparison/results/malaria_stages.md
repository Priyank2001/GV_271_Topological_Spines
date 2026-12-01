# malaria: what the spine shows

1787 P. berghei cells (Malaria Cell Atlas, Smart-seq2); kNN graph (k = 15) on 20 principal components; f = density; persistence threshold 0.19. Life stages are the authors' labels (ShortenedLifeStage3; not used to build anything).

9 peaks, 10 saddles. Adjusted Rand index of the peak regions with the life stages: 0.66; with the samples as collected: 0.51.

| Peak = mostly | Cells | Largest stage | Persistence | Top genes (higher than the rest) | Found in 12 settings |
|---|---|---|---|---|---|
| Merozoite + Ring | 473 | 48% | highest | LSA3, Membrane associated histidine-rich… (1145900), Plasmodium RESA N-terminal… (1229000), Membrane associated histidine-rich… (1145800), EXP2 | 100% |
| Oocyst + Ookinete | 290 | 87% | 0.40 | Cap380, chitinase, PBANKA_0622961, PIMMS43, SOAP | 100% |
| Sporozoite (salivary gland) + Sporozoite (injected) | 249 | 58% | 0.38 | UIS4, PBANKA_0622961, CSP, PBANKA_1465051, MSP7-like protein (1349300) | 100% |
| Schizont + Trophozoite | 192 | 62% | 0.27 | Serine repeat antigen 1, S-antigen, MSP1, Cytoadherence linked asexual protein, Serine repeat antigen 2 | 100% |
| Liver stage | 149 | 100% | 0.32 | Fam-c protein (0519500), LISP2, LISP1, Merozoite surface protein 3 (0518900), Histone H2B (0941800) | 92% |
| Female gametocyte | 128 | 98% | 0.60 | P25, P28, Pv-fam-g protein (1318600), DMC1, Glideosome-associated protein 40 | 100% |
| Schizont | 126 | 98% | 0.39 | HSP101, EXP1, PV1, Acyl-CoA synthetase (0311800), Duffy-binding protein | 75% |
| Ookinete | 101 | 100% | 0.24 | chitinase, WARP, P28, SOAP, Apical ring associated protein 1 | 67% |
| Male gametocyte | 79 | 92% | 0.60 | Tubulin alpha chain (0522700), NEK3, beta-tubulin, Dynein heavy chain (0416100), MiGS | 100% |

Saddles (highest first: the stages that grade into each other most easily). 7 of 10 join stages that follow each other in the life cycle (a random pair of peaks: 42%).

* Oocyst + Ookinete -- Ookinete: saddle at 0.54 (merge)
* Merozoite + Ring -- Sporozoite (salivary gland) + Sporozoite (injected): saddle at 0.51 (merge)  (not a life-cycle step)
* Merozoite + Ring -- Oocyst + Ookinete: saddle at 0.45 (merge)  (not a life-cycle step)
* Merozoite + Ring -- Schizont + Trophozoite: saddle at 0.37 (merge)
* Schizont -- Schizont + Trophozoite: saddle at 0.35 (merge)
* Merozoite + Ring -- Liver stage: saddle at 0.35 (merge)
* Liver stage -- Schizont + Trophozoite: saddle at 0.34 (loop)  (not a life-cycle step)
* Female gametocyte -- Ookinete: saddle at 0.21 (merge)
* Merozoite + Ring -- Female gametocyte: saddle at 0.16 (loop)
* Merozoite + Ring -- Male gametocyte: saddle at 0.07 (merge)

Life-cycle steps counted: sgSpz-bbSpz, bbSpz-EEF, sgSpz-EEF, EEF-Merozoite, Merozoite-Ring, Ring-Trophozoite, Trophozoite-Schizont, Schizont-Merozoite, Ring-Male, Ring-Female, Trophozoite-Male, Trophozoite-Female, Male-Ookinete, Female-Ookinete, Ookinete-Oocyst, Oocyst-sgSpz.

Stability: settings k in (10, 15, 20, 30) x threshold in (0.12, 0.19, 0.25); a peak is found when some peak there shares at least half of its cells (Jaccard >= 0.5).
