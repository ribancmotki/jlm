Source:https://deepwiki.com/kollarsandor/JLM
---

# 1. JAIDE v40 Áttekintés

A JAIDE (v40) egy nagy teljesítményű Nagy Nyelvi Modell (LLM) architektúra, amelyet a **Reversible Scatter Flow (RSF)** paradigmára építettek fel a nulláról. A hagyományos Transformer vagy CNN architektúráktól eltérően a JAIDE bijektív csatolórétegeket alkalmaz, amelyek $O(1)$ memória-visszaterjesztést tesznek lehetővé, valamint egy paraméter nélküli Haar-wavelet keverőblokkot, amelyet **OFTB**-nek neveznek.

A rendszert nagy teljesítményű végrehajtásra tervezték különféle hardvereken, a szabványos CPU-któl a többGPU-s B200 klasztereken át a kvantum-relációs gráfokig.

### Az alapvető tervezési filozófia: RSF

A JAIDE magja a Reversible Scatter Flow. Egy egyedi számítási primitívet vezet be: a **kereszt-affin csatolást**.

*   **Bijektivitás**: Minden előre irányú menetnek pontos algebrai inverze van, biztosítva, hogy a feldolgozás során ne következzen be információveszteség.
*   **Memóriahatékonyság**: Mivel a hálózat visszafordítható, az aktivációkat nem kell tárolni a visszaterjesztéshez. A `backwardFromOutputs` függvény menet közben rekonstruálja a bemeneteket a kimenetekből, az $O(1)$ memóriakomplexitást megőrizve a mélységhez képest.

### Kulcsfontosságú alrendszerek

#### 1. Alaparchitektúra és memória
A JAIDE egyedi `Tensor` rendszert és speciális memóriafoglalók készletét alkalmazza, beleértve az `Arena`, `Slab` és `Buddy` stratégiákat, a szálbiztos, nagy teljesítményű adatkezelés érdekében.

#### 2. RSF feldolgozási folyamat
Az `RSFLayer` affin transzformációkat hajt végre, míg az `OFTB` blokk a fraktális keverést végzi. Ez az önfigyelem $O(N^2)$ komplexitását determinisztikus pillangó-keveréssel (`rsf_scatter`) váltja fel.

#### 3. NSIR (Kvantum-relációs gráf)
A `SelfSimilarRelationalGraph` kvantumlogikát (Hadamard, CNOT kapuk) integrál a klasszikus aktivációval a hierarchikus következtetéshez. Ezt a `ReasoningOrchestrator` vezényli, és az `ESSO` optimalizálja.

#### 4. Hardveres gyorsítás és elosztott tanítás
A JAIDE többháttér-rendszert támogat, **Futhark**-ot használva GPU kernelekhez (CUDA/OpenCL) és **Clash**-t RTL hardverszintézishez. Az elosztott tanítást a `DistributedTrainer` és a `GPUCoordinator` kezeli.

### Wiki navigáció
*   **Első lépések és build rendszer**: Útmutató a különböző futtatható fájlok, például a `jaide-inference-server` és a `jaide-distributed-futhark` elkészítéséhez.
*   **Architektúra áttekintés: RSF paradigma**: Mélyebb betekintés a bijektív csatolás és az $O(1)$ visszaterjesztés matematikai alapjaiba.
*   **Inference Server API**: Dokumentáció a HTTP/1.1 REST API-hoz és a belső kérés-életciklushoz.
*   **Biztonság, ellenőrzés és adatvédelem**: A ZK-SNARK által ellenőrzött következtetés és a homomorf titkosítás áttekintése.

---

# 1.1 Első lépések és build rendszer

Ez az oldal részletezi a JAIDE v40 build infrastruktúráját, a futtatható célokat és a hardveres gyorsítás integrációs folyamatát. A JAIDE a Zig build rendszert használja a magas szintű logika, a C-alapú Futhark kernelek és az elosztott tanítási komponensek közötti összetett függőségek kezelésére.

## Build rendszer áttekintése

A JAIDE Zig 0.13.0+ verzióval épül. A `build.zig` szkript több futtatható fájl fordítását vezényli, és kezeli a Futhark által generált C kód és a CUDA könyvtárak integrációját.

### Alapvető futtatható fájlok

A build rendszer több speciális binárist állít elő:

| Futtatható neve | Forrásgyökér | Cél |
| :--- | :--- | :--- |
| `jaide` | `main.zig` | Az általános modellműveletek elsődleges belépési pontja. |
| `jaide-inference-server` | `src/inference_server_main.zig` | HTTP/1.1 REST API szerver modell telepítéshez. |
| `jaide-distributed-futhark` | `src/main_distributed_futhark.zig` | Többcsomópontos tanítási bináris Futhark GPU gyorsítással. |

### Build konfiguráció és jelzők

A build folyamat szabványos Zig jelzőkkel és egyéni opciókkal konfigurálható:

*   **Szabványos opciók**: Célarchitektúra és optimalizálási szint (`-Doptimize=ReleaseFast`, stb.).
*   **GPU gyorsítás**: A `-Dgpu=true` jelzővel engedélyezhető a Futhark CUDA háttér és az NVIDIA könyvtárakhoz való kapcsolódás.
*   **Modulrendszer**: Az alapvető relációs logika a `core_relational` modulban van beágyazva.

---

## Futhark C integrációs folyamat

A JAIDE a Futhark-ot használja nagy teljesítményű GPU kernelekhez. Ezeket a kerneleket C-re fordítják, majd a `linkLibC` és az `addCSourceFile` segítségével integrálják a Zig binárisokba.

### Integrációs folyamat
1.  **Kernel forrás**: A Futhark kernelek előre C fájlokra vannak fordítva, amelyek az `src/hw/accel/` könyvtárban találhatók.
2.  **Kapcsolódás**: A Zig fordító `-O2` optimalizálási jelzőkkel kapcsolja össze ezeket a C forrásokat.
3.  **Include útvonalak**: A Futhark kontextus és az átlátszatlan típusok fejlécfájljai hozzáadódnak az include útvonalhoz.
4.  **CUDA függőségek**: Ha a `-Dgpu=true` be van állítva, a build rendszer kapcsolódik a `cuda`, `cudart`, `nvrtc` és `nccl` könyvtárakhoz.

---

## Elosztott tanítás konfigurációja

A `jaide-distributed-futhark` futtatható fájlt többGPU-s környezetekhez tervezték, kifejezetten az NVIDIA B200 hardvert célozva.

### Környezeti változók
Az elosztott tréner több környezeti változóra támaszkodik a vezényléshez:
*   `WORLD_SIZE`: A tanítási csomópontok teljes száma.
*   `RANK`: Az aktuális csomópont egyedi azonosítója (0-tól WORLD_SIZE-1-ig).
*   `MASTER_ADDR` / `MASTER_PORT`: A mestercsomópont koordinációs címe.
*   `JAIDE_NCCL_ID_PATH`: Az NCCL bootstrap ID fájl elérési útja (alapértelmezés: `/tmp/jaide_nccl_id`).

### NCCL bootstrapping
A 0. rang egyedi NCCL ID-t generál az `ncclGetUniqueId` segítségével, és egy megosztott fájlrendszerbe írja. A többi rang megvárja a `.ready` fájlt, majd beolvassa az ID-t a `GPUCoordinator` inicializálásához.

---

## Inference Server CLI

A `jaide-inference-server` konfigurálható REST API-t biztosít. A konfiguráció parancssori argumentumokon vagy környezeti változókon keresztül adható meg.

### CLI opciók
A szerver a következő argumentumokat támogatja:
*   `--port <port>`: A figyelési port (alapértelmezés: 8080).
*   `--host <host>`: A kötési hoszt (alapértelmezés: 0.0.0.0).
*   `--model <path>`: A JAIDE bináris modellfájl elérési útja.
*   `--require-api-key`: Engedélyezi az API kulcs érvényesítését a kérésekhez.

### Életciklus
1.  **Inicializálás**: Inicializál egy `GeneralPurposeAllocator`-t és egy `InferenceServer`-t.
2.  **Modell betöltése**: Betölti a modellt a megadott útvonalról a `server.loadModel(path)` segítségével.
3.  **Indítás**: Elkezdi figyelni a HTTP kéréseket.

---

## Tesztelési infrastruktúra

A JAIDE átfogó tesztcsomagot tartalmaz, amely a Zig build rendszeren keresztül érhető el. Minden fő alrendszernek dedikált tesztlépése van.

| Parancs | Tesztelt alrendszer | Forrásfájl |
| :--- | :--- | :--- |
| `zig build test-tensor` | N-dimenziós tenzorok | `src/core/tensor.zig` |
| `zig build test-rsf` | Reversible Scatter Flow | `src/processor/rsf.zig` |
| `zig build test-nsir` | Relációs gráf mag | `src/core_relational/nsir_core.zig` |
| `zig build test-all` | Teljes rendszer | Mindegyik fentebb |

---

# 1.2 Architektúra áttekintés: RSF paradigma

A JAIDE (v40) architektúra a **Reversible Scatter Flow (RSF)** paradigmára épül. A hagyományos Transformer vagy CNN architektúráktól eltérően az RSF bijektív csatolórétegeket alkalmaz, amelyek pontos algebrai invertálhatóságot biztosítanak. Ez a tulajdonság lehetővé teszi az $O(1)$ memóriakomplexitást a visszaterjesztés során azáltal, hogy menet közben rekonstruálja az aktivációkat, kiküszöbölve az aktiváció-gyorsítótárazás szükségességét.

## Az RSF számítási primitív

Az RSF a szabványos LLM komponensek (önfigyelem, MLP, LayerNorm) teljes készletét egyetlen, kizárólagos számítási primitívvel váltja fel: a **Kereszt-Affin Csatolórétegével**.

### LayerCore struktúra
Minden RSF réteg a `LayerCore` struktúrával van definiálva, amely pontosan négy tanulható tenzort tartalmaz. Nincsenek lekérdezési, kulcs- vagy értékmátrixok, és nincsenek rejtett állapotkapuk.

| Tenzor | Szimbólum | Alak | Szerep |
| :--- | :--- | :--- | :--- |
| `s_weight` | $W_s$ | `[dim, dim]` | Skálázási transzformációs súlyok |
| `t_weight` | $W_t$ | `[dim, dim]` | Fordítási transzformációs súlyok |
| `s_bias` | $b_s$ | `[1, dim]` | Skálázási transzformációs torzítás |
| `t_bias` | $b_t$ | `[1, dim]` | Fordítási transzformációs torzítás |

### Előre irányú és inverz műveletek
Az adatfolyam egy csatolórétegben felosztja a bemenetet $x$-et két félre $[x_1, x_2]$. A transzformáció a következőképpen van definiálva:

1.  **Skálaszámítás**: $scale = \exp(\text{clip}(W_s \cdot x_2 + b_s))$
2.  **Affin transzformáció 1**: $y_1 = x_1 \odot scale$
3.  **Fordítás számítása**: $trans = W_t \cdot y_1 + b_t$
4.  **Affin transzformáció 2**: $y_2 = x_2 + trans$

Mivel ezek a műveletek affinok, az inverz pontosan kiszámítható a lépések megfordításával és kivonás/osztás alkalmazásával.

### $O(1)$ memória visszaterjesztés
A `backwardFromOutputs` függvény $O(1)$ memóriaskálázást ér el a modell mélységéhez képest. Ahelyett, hogy elfogadna egy gyorsítótárat az előre irányú aktivációkból, elfogadja a kimeneti tenzorokat $y_1, y_2$ és belsőleg rekonstruálja a bemeneteket $x_1, x_2$ a gradiensek kiszámítása előtt.

## OFTB: Ortogonális Fraktális Transzformációs Blokk

Az RSF csatolórétegek között a JAIDE az **OFTB**-t használja determinisztikus keveréshez. Ez az önfigyelem $O(N^2)$ komplexitását Haar-szerű pillangó-keveréssel váltja fel.

Az OFTB biztosítja, hogy a tenzor minden dimenziója kölcsönhatásba lépjen anélkül, hogy információt veszítene. Invertálhatóságát formálisan Lean4 bizonyítékokkal ellenőrzik, hogy az `oftb_invertible` és `oftb_invertible_rev` tulajdonságok teljesüljenek a `ScaleAlgebra` axiómák alatt.

## Alrendszer integráció

A JAIDE architektúra öt fő alrendszer összetétele, amelyek együttesen működnek:

1.  **RSF (Reversible Scatter Flow)**: Az alapvető neurális gerinc, amely a bijektív transzformációs folyamatot biztosítja.
2.  **NSIR (Non-linear Self-Similar Information Retrieval)**: Egy kvantum-relációs gráfrendszer, amely a tudást összefonódott qubitként és csomópontokként reprezentálja.
3.  **MGT (Morpheme-Guided Tokenizer)**: Egy hibrid tokenizáló, amely a szöveget morfológiai egységekre (előtagok, gyökök, utótagok) bontja.
4.  **SSI (Structured Sequence Index)**: Egy 64-vödör hash-fa az $O(\log N)$ szekvenciaszegmens-lekéréshez.
5.  **SFD (Stochastic Fisher Diagonal)**: Egy másodrendű optimalizáló, amely Fisher Információs mátrix közelítéseket használ a visszafordítható folyamatok stabil tanításához.

## Architektúrális összehasonlítás

Az RSF paradigma eltérést jelent a mélytanulás „Standard Modelljétől":

| Jellemző | Transformer | RSF (JAIDE) |
| :--- | :--- | :--- |
| **Keverés** | Önfigyelem ($O(N^2)$) | OFTB pillangó ($O(N \log N)$) |
| **Aktiváció** | ReLU / GeLU (nem invertálható) | Affin csatolás (bijektív) |
| **Memória** | $O(\text{rétegek} \times \text{köteg})$ | $O(1)$ (helybeni rekonstrukció) |
| **Normalizálás** | LayerNorm / RMSNorm | Determinisztikus skálázás |
| **Primitívek** | Figyelem + MLP | `LayerCore` ($W_s, W_t, b_s, b_t$) |

---

# 2. Alapvető adatstruktúrák

A JAIDE v40 architektúra speciális alapvető adatstruktúrákra támaszkodik, amelyeket nagy teljesítményű neurális feldolgozásra, memóriabiztonságra és kriptográfiai integritásra terveztek. Ezek a struktúrák adják a Reversible Scatter Flow (RSF) motor és a Non-linear Self-Similar Information Retrieval (NSIR) gráfrendszer gerincét.

### Tenzorkönyvtár
A `Tensor` struktúra a JAIDE-ban az adatmanipuláció elsődleges egysége. N-dimenziós tömböket támogat (legfeljebb 8 dimenzióig) explicit `Shape` és `Stride` kezeléssel.

Főbb jellemzők:
*   **Referenciaszámlálás és CoW:** A tenzorok atomi referenciaszámlálást és Copy-on-Write (CoW) mechanizmust alkalmaznak a szükségtelen memóriamásolás minimalizálásához a gráftranszformációk során.
*   **SIMD optimalizálás:** Az alapvető műveletek a `Vec8`-at, egy 256 bites SIMD vektort (8x f32) használják az elemenkénti számítások gyorsítására.
*   **Rugalmas foglalás:** A tenzorok különböző memóriafoglalási stratégiákkal inicializálhatók, beleértve az `Arena`, `Pool`, `Slab` és `Buddy` foglalókat.

### Memóriakezelés
A JAIDE többszintű memóriakezelési rendszert valósít meg az `src/core/memory.zig`-ben az LLM tanítás és következtetés változékony igényeinek kezelésére.

A rendszer a biztonságot és a teljesítményt hangsúlyozza:
*   **Biztonságos nullázás:** Dedikált függvények, mint a `secureZeroMemory`, biztosítják, hogy az érzékeny súlyadatok vagy közbenső aktivációk törlődjenek a RAM-ból a felszabadítás után.
*   **Szálbiztonság:** A foglalókat `Mutex` és `CondVar` primitívek védik a nagymértékben párhuzamosított munkaterhelések támogatásához.

### Típusprimitívek
A szabványos lebegőpontos típusokon túl a JAIDE egyedi fixpontos struktúrákat alkalmaz az `src/core/types.zig`-ben a determinisztikus számításhoz és a ZK-SNARK kompatibilitáshoz.

| Típus | Mögöttes reprezentáció | Pontosság | Cél |
| :--- | :--- | :--- | :--- |
| `FixedPoint16` | `i16` | Q8.8 | Alacsony pontosságú aktivációk |
| `FixedPoint32` | `i32` | Q16.16 | Szabványos súlyok |
| `Fixed32_32` | `i64` | Q32.32 | Nagy pontosságú akkumulátorok |

### Modell I/O és perzisztencia
Az `src/core/io.zig`-ben lévő perzisztencia réteg kezeli a JAIDE40 bináris formátumot. Memory-Mapped I/O (`MMAP`) segítségével hatékonyan tölti be a nagy modellfájlokat anélkül, hogy kimerítené a rendszermemóriát.

Az I/O alrendszer szigorú biztonsági korlátokat érvényesít:
*   **Integritás:** SHA-256 ellenőrzőösszegek és mágikus fejlécek (pl. `0x4A414944`) érvényesítése az importálás során.
*   **Erőforráskorlátok:** A maximális fájlméretek és útvonalhosszak érvényesítve vannak az erőforrás-kimerítési támadások megelőzésére.

---

# 2.1 Tenzorkönyvtár

A **Tenzorkönyvtár** biztosítja az alapvető N-dimenziós tömb primitíveket, amelyeket a JAIDE architektúra egészében használnak. Nagy teljesítményű numerikus számításra tervezték, Copy-on-Write (CoW) szemantikával, SIMD-gyorsított műveletekkel és szálbiztos referenciaszámlálással.

## Alapvető adatstruktúrák

### A Shape struktúra
A `Shape` struktúra kezeli a tenzor dimenzionalitását és memóriaelrendezését (lépésközök). Legfeljebb 8 dimenziót támogat.

*   **Folytonosság**: Egy alak akkor tekinthető folytonosnak, ha lépésközei megegyeznek az egymást követő dimenziók szorzatával.
*   **Sugárzás**: A könyvtár sugárzási logikát valósít meg annak meghatározásához, hogy egy forrásalak kiterjeszthető-e egy célalakra.

### A Tensor struktúra
A `Tensor` az `f32` értékek tárolásának elsődleges adatstruktúrája. Igazított memóriaelrendezést (32 bájtos igazítás) alkalmaz a SIMD optimalizálások megkönnyítéséhez.

| Mező | Típus | Leírás |
| :--- | :--- | :--- |
| `data` | `[]align(32) f32` | A tenzor adatainak aktív nézete. |
| `base_data` | `[]align(32) f32` | Az eredeti lefoglalt memóriablokk. |
| `shape` | `Shape` | A dimenziókat és lépésközöket leíró metaadatok. |
| `refcount` | `*usize` | Atomi számláló a memóriakezeléshez. |
| `cow` | `*bool` | Jelző, amely jelzi, hogy a tenzor Copy-on-Write módban van-e. |

---

## Memóriakezelés és életciklus

A könyvtár **Referenciaszámlálási** rendszert valósít meg **Copy-on-Write (CoW)** funkcióval. Amikor egy tenzort megosztanak (a `retain` segítségével), a `cow` jelzője `true`-ra van állítva. Minden ezt követő mutáló műveletnek először `clone`-t kell kiváltania, ha a referenciaszám nagyobb mint 1.

### Gyártási metódusok
A tenzorok különböző speciális foglalókkal inicializálhatók:
*   `init`: Szabványos foglaló.
*   `initWithArena`: `ArenaAllocator`-t használ a kötegelt felszabadítású memóriához.
*   `initWithPool`: `PoolAllocator`-t használ rögzített méretű blokkokhoz.
*   `initWithSlab`: `SlabAllocator`-t használ.
*   `initWithBuddy`: `BuddyAllocator`-t használ kettő hatványú méretezéshez.

### Szálbiztonság
A referenciaszámlálási műveletek (`retain` és `release`) atomi utasításokat (`@atomicRmw`, `fetchSub`) használnak a szálbiztonság biztosítására a többszálú tanítás vagy következtetés során.

---

## Teljesítményoptimalizálások

### SIMD vektorizáció
A könyvtár a Zig `@Vector` típusát használja SIMD műveletek végrehajtásához. A `Vec8` (8 `f32` elemből álló vektor) a szabványos szélesség az elemenkénti összeadásokhoz, szorzásokhoz és skaláris szorzatokhoz.

### Mátrixszorzás (Matmul)
A könyvtár két elsődleges matmul implementációt biztosít:
1.  **Comptime Matmul**: Egy `MatmulComptime` függvény, amely fordítási időben generál kibontott ciklusokat meghatározott dimenziókhoz.
2.  **Runtime Matmul**: Egy gyorsítótár-barát `i-p-j` implementáció, amelyet a CPU gyorsítótár-találatok maximalizálására terveztek nagy méretű mátrixműveletek során.

### Indexelés és iteráció
A `TensorIterator` struktúra lehetővé teszi a nem folytonos tenzorok hatékony bejárását a többdimenziós indexek kezelésével és az eltolások kiszámításával a lépésközök alapján.

| Metódus | Leírás |
| :--- | :--- |
| `advance()` | Növeli az iterátort, kezelve a lépésköz-alapú ugrásokat és a dimenzió-burkolást. |
| `isContiguous()` | Ellenőrzi, hogy az adatok lineárisan vannak-e elrendezve, lehetővé téve az optimalizált `memcpy` vagy SIMD útvonalakat. |

---

## Benchmarking és ellenőrzés

A könyvtár kiterjedt stresszteszteket és benchmarkokat tartalmaz a teljesítmény és a helyesség biztosítására.

*   **Refcount stresszteszt**: Ellenőrzi, hogy az atomi `retain` és `release` műveletek megakadályozzák-e a memóriaszivárgást és a versenyhelyzeteket nagy párhuzamosság esetén (pl. 12 szál, egyenként 15 000 művelettel).
*   **Matmul benchmarkok**: Méri az átviteli sebességet GFLOPS-ban különböző mátrixméretekre (128-tól 1024-ig).
*   **Elemenkénti benchmarkok**: Nyomon követi a sávszélességet (GB/s) a `fill`, `add` és `mul` műveletekhez nagy tenzorokon (4M elem).

---

# 2.2 Memóriakezelés

A JAIDE memóriakezelési rendszer többszintű foglalási infrastruktúrát biztosít, amelyet nagy teljesítményű neurális feldolgozásra, szálbiztos párhuzamos hozzáférésre és kriptográfiai biztonságra terveztek. A rendszer az alacsony szintű oldal- és virtuális memória segédprogramoktól a speciális stratégiákig terjed, mint a Buddy és Slab foglalók, integrálva a biztonságos nullázást és az AEAD-titkosított tárolást az érzékeny modellsúlyokhoz.

## Foglalási stratégiák

A JAIDE több foglalási stratégiát valósít meg a töredezettség minimalizálása és az átviteli sebesség maximalizálása érdekében a Reversible Scatter Flow (RSF) előre és visszafelé irányuló menetei során.

### Arena és ArenaAllocator
Az `Arena` egy rögzített méretű, szálbiztos memóriablokk, amelyet tranziens számításokhoz használnak, ahol az összes memória egyszerre kerül visszaigénylésre. Az `ArenaAllocator` ezt kiterjeszti egy növekvő pufferlista kezelésével, szabványos `std.mem.Allocator` interfészt biztosítva.

*   **Kulcsfüggvény**: Az `alloc(size, alignment)` a következő eltolást a `mem.alignForward` segítségével számítja ki, és atomi-szerű frissítéseket hajt végre `Mutex` védelemmel.
*   **Biztonság**: Mindkettő támogatja a `secureDeinit` és `secureReset` funkciókat, amelyek a `secureZeroMemory`-t használják az adatok törlésére a szülő foglalónak való visszaadás előtt.

### Slab és Pool foglalók
Az egyenletes objektumok (mint az NSIR gráfcsomópontok vagy SSI hash bejegyzések) gyakori foglalásához a JAIDE speciális struktúrákat használ:
*   **SlabAllocator**: Nagy „slab" memóriablokkokat kezel, amelyek kisebb, egyenlő méretű darabokra vannak felosztva a külső töredezettség kiküszöbölésére.
*   **PoolAllocator**: Egyetlen típus nagyon nagy frekvenciájú foglalásához/felszabadításához optimalizált speciális verzió.

### Buddy és Page foglalók
*   **BuddyAllocator**: A bináris buddy rendszert valósítja meg változó méretű foglalások biztosítására, miközben fenntartja a magas memóriakihasználtságot és minimalizálja a töredezettséget.
*   **PageAllocator**: Közvetlenül az operációs rendszer virtuális memóriarendszerével kommunikál, érvényesítve a `MemoryConfig.PAGE_SIZE`-t (4KB vagy 16KB az architektúrától függően).

## Szálbiztos struktúrák

A JAIDE lock-free és finomgranulált zárolási struktúrákat alkalmaz annak biztosítására, hogy a neurális feldolgozási folyamat teljesítményes maradjon a többmagos rendszereken.

### LockFreeQueue
Elsősorban a `ChaosCoreKernel`-ben használják feladatütemezéshez és az `InferenceServer`-ben kérés-sorba állításhoz. Nem blokkoló MPMC (Multiple-Producer Multiple-Consumer) sort valósít meg atomi primitívek segítségével.

### ReadWriteLock
A `ReadWriteLock` több egyidejű olvasót engedélyez, de kizárólagos írókat. Ez kritikus az `RSFLayer` súlytenzoraihoz, ahol sok szál olvashatja a súlyokat következtetéshez, de csak az `SFD` optimalizáló írhat frissítéseket.

## Biztonságos memória és titkosított tárolás

A JAIDE közvetlenül a memóriarétegbe integrálja a biztonságot a modell szellemi tulajdonának és a felhasználói adatok védelmére.

### Biztonságos nullázás
A `secureZeroMemory` függvény biztosítja, hogy az érzékeny adatok (mint a titkosítatlan súlyok vagy privát kulcsok) fizikailag törlődjenek a RAM-ból. Ez érvényesítve van az `Arena.secureDeinit`-ben és az `ArenaAllocator.secureDeinit`-ben.

### AEAD titkosított tárolás
A modellkomponensek tartós tárolásához a JAIDE Hitelesített Titkosítást Kapcsolódó Adatokkal (AEAD) alkalmaz.
*   **Implementáció**: Amikor a `Model I/O` rendszer lemezre ír, az adatokat AEAD burkolóba csomagolhatja (jellemzően AES-GCM vagy ChaCha20-Poly1305).
*   **Integritás**: Ez biztosítja, hogy a modellsúlyokat ne lehessen megváltoztatni vagy elolvasni a megfelelő visszafejtési kulcsok nélkül, amelyeket a `jaide-inference-server` indításakor ellenőriznek.

## Virtuális memória segédprogramok

A rendszer alacsony szintű vezérlést biztosít a memória-leképezés és az igazítás felett a SIMD és GPU adatátvitelek támogatásához.

| Segédprogram | Cél | Kódreferencia |
|:---|:---|:---|
| `MemoryConfig` | Meghatározza a `PAGE_SIZE`-t és a `CACHE_LINE_SIZE`-t (128 bájt) | `src/core/memory.zig` |
| `alignForwardChecked` | Biztonságosan igazítja a címeket túlcsordulás-érzékeléssel | `src/core/memory.zig` |
| `runtimeAlignedAlloc` | Futásidőben foglal memóriát meghatározott igazítással | `src/core/memory.zig` |
| `isPow2` | Ellenőrzi, hogy egy igazítás kettő hatványa-e | `src/core/memory.zig` |

---

# 2.3 Modell I/O és perzisztencia

Ez a szakasz részletezi a **JAIDE40** bináris modellformátumot, egy speciális perzisztencia réteget, amelyet a JAIDE LLM komponensek nagy teljesítményű szerializálásához és biztonságos visszaállításához terveztek. A rendszer kezeli a Reversible Scatter Flow (RSF) rétegek, a Morpheme-Guided Tokenizer (MGT), az NSIR relációs gráf és a Stochastic Fisher Diagonal (SFD) optimalizáló összetett állapotát.

## JAIDE40 bináris formátum specifikáció

A JAIDE40 formátum egy strukturált bináris tároló, amely SHA-256 ellenőrzőösszegekkel biztosítja az adatintegritást, és verzióvezérelt metaadatokat biztosít JSON formátumban.

### Fájlstruktúra áttekintése
A formátum fejlécek és adatblokkok szigorú sorrendjét követi:
1.  **Mágikus fejléc**: Egy rögzített 8 bájtos karakterlánc `JAIDE40\x00`.
2.  **Verzió**: Egy 32 bites little-endian egész szám.
3.  **Metaadat hossza**: A JSON metaadatblokk mérete.
4.  **Metaadat JSON**: UTF-8 kódolású karakterlánc, amely tartalmazza a modell konfigurációját (dimenziók, rétegszámok).
5.  **Komponensblokkok**: Szerializált adatok az RSF, Ranker, MGT és Learned Embeddings számára.

### Metaadat séma
A `ModelMetadata` struktúra tartalmazza a modell memóriában való rekonstruálásához szükséges architektúrális paramétereket.

| Mező | Típus | Leírás |
| :--- | :--- | :--- |
| `model_name` | `[]const u8` | Ember által olvasható azonosító. |
| `rsf_layers` | `usize` | Bijektív csatolórétegek száma. |
| `rsf_dim` | `usize` | Rejtett dimenzió mérete. |
| `mgt_vocab_size` | `usize` | Az MGT szókincsének összes tokenje. |
| `created_timestamp`| `i64` | A modell létrehozásának Unix epocha. |

## Komponens szerializáció

A JAIDE minden alrendszere saját `save` és `load` logikát valósít meg, amelyet a `ModelFormat` struktúra vezényel.

### Learned Embedding perzisztencia
A `LearnedEmbedding` komponens egy specifikus mágikus fejlécet (`0x4A454D42`, JEMB) használ. Szerializálja a súlytenzort, a szókincs méretét és a dimenziót. A `load` során a gradiens és a sebesség tenzorokat nullára inicializálja, mivel ezeket általában nem tartják fenn a csak következtetési modellekhez.

### NSIR gráf és SSI index
*   **NSIR mag**: A `SelfSimilarRelationalGraph` megőrzi topológiáját (csomópontok és élek) a kvantumkapu-állapotokkal együtt.
*   **SSI**: A Structured Sequence Index megőrzi 64-vödör hash-fáját és Merkle-szerű hash-eit, hogy az $O(\log N)$ lekérési sebesség munkamenetek között is megmaradjon.

### SFD optimalizáló állapot
Az `SFD` optimalizáló megőrzi másodrendű állapotát, beleértve a Fisher diagonális becsléseket és a MARS variancia-csökkentő paramétereket, lehetővé téve a tanítás folytatását pontos görbületi információkkal.

## Adatfolyam: Modell importálás és érvényesítés

Az importálási folyamat több érvényesítési szakaszt tartalmaz a sérült vagy rosszindulatú modellfájlok betöltésének megakadályozásához.

### Importálási folyamat
1.  **Fejléc ellenőrzése**: Ellenőrzi a `MAGIC_HEADER`-t.
2.  **Ellenőrzőösszeg érvényesítése**: SHA-256 hash-eket számít a komponensblokkok ellenőrzéséhez a tárolt ellenőrzőösszegekkel szemben.
3.  **JSON fertőtlenítés**: A `fromJson` függvény érvényesíti az UTF-8 kódolást és biztosítja, hogy az adott `CURRENT_VERSION`-hoz szükséges összes mező jelen legyen.
4.  **Memória-leképezés**: A nagy tenzor adatokat gyakran `MMAP` segítségével kezelik, hogy igény szerinti lapozásos hozzáférést tegyenek lehetővé a modellsúlyokhoz anélkül, hogy kimerítené a RAM-ot.

## Biztonság és integritás

A JAIDE-ban a perzisztencia meg van erősítve a gyakori I/O sebezhetőségek ellen:

*   **Biztonságos nullázás**: A `secureZeroBytes` függvény `volatile` mutatókat használ annak biztosítására, hogy az érzékeny adatok (mint a visszafejtett súlyok vagy entrópia pufferek) fizikailag törlődjenek a RAM-ból.
*   **Útvonal érvényesítés**: Az `MMAP` segédprogram és az `IoConfig` érvényesíti a `MAX_PATH_LEN`-t (4096) és a `SECURE_FILE_MODE`-ot (0o600) a könyvtár-bejárás és a jogosulatlan hozzáférés megakadályozásához.
*   **Erőforráskorlátok**: A `MAX_METADATA_SIZE` 10MB-ra van korlátozva a túlméretezett JSON hasznos terheléseken keresztüli Denial of Service (DoS) megakadályozásához.

## Hibakezelés
A rendszer átfogó `ModelError` készletet definiál a perzisztencia műveletek során bekövetkező hibák kategorizálásához.

| Hiba | Ok |
| :--- | :--- |
| `InvalidMagicHeader` | A fájl nem `JAIDE40\x00`-val kezdődik. |
| `ChecksumMismatch` | Adatsérülés észlelve SHA-256 segítségével. |
| `UnsupportedVersion` | A modell verziója újabb, mint az aktuális futtatókörnyezet. |
| `InvalidMetadata` | A JSON elemzés sikertelen, vagy hiányoznak a szükséges mezők. |

---

# 3. Neurális feldolgozási folyamat

A JAIDE v40 neurális feldolgozási folyamata irányítja az információ áramlását a nyers bemeneti tokenektől a magas dimenziós relációs reprezentációkig. A hagyományos Transformer architektúráktól eltérően, amelyek önfigyelemre támaszkodnak, a JAIDE **Reversible Scatter Flow (RSF)** paradigmát alkalmaz. Ez a megközelítés biztosítja, hogy az előre irányú menet minden transzformációja matematikailag invertálható legyen, lehetővé téve az $O(1)$ memóriakomplexitást a visszaterjesztés során az aktivációk menet közbeni rekonstruálásával.

### Folyamat áttekintése

A folyamat három elsődleges szakaszból áll:
1.  **MGT tokenizálás**: Szöveg konvertálása morfémaalapú tokensorozatokká.
2.  **Beágyazás**: Tokenek leképezése folytonos vektortérbe a `LearnedEmbedding` segítségével.
3.  **RSF feldolgozás**: Visszafordítható rétegek halmaza, amelyek **OFTB** pillangó-keveréssel váltakoznak az információ propagálásához a teljes jellemződimenziókban.

---

### Komponens áttekintése

#### 3.1 RSF processzor (Reversible Scatter Flow)
Az `RSF` rendszer az elsődleges számítási motor. `RSFLayer` példányokból áll, amelyek affin csatolási mechanizmust valósítanak meg. Minden réteg felosztja a bemeneti tenzort, nem lineáris transzformációt alkalmaz (skálázás és fordítás) az egyik félre a másik alapján, majd felcseréli őket. Ez a struktúra biztosítja, hogy a Jacobi-determináns könnyen kiszámítható legyen és az inverz stabil legyen.
*   **Kulcsstruktúra**: A `LayerCore` kezeli a súlyokat (`s_weight`, `t_weight`) és a torzításokat.
*   **Inicializálás**: Xavier inicializálást használ a variancia fenntartásához mély halmozásokon keresztül.
*   **Memória**: Az aktivációkat nem tárolják; a `backward()` hívások során rekonstruálják őket.

#### 3.2 OFTB: Ortogonális Fraktális Transzformációs Blokk
Az `OFTB` globális keverést biztosít a csatolórétegek között. Keverés nélkül az RSF csatolórétegek csak a jellemzőtér felét transzformálnák a másikhoz képest. Az `OFTB` Haar-szerű pillangó transzformációt valósít meg, amely biztosítja, hogy minden dimenzió kölcsönhatásba lépjen minden más dimenzióval $\log(N)$ lépésen keresztül.
*   **Formális ellenőrzés**: Ennek a blokknak az invertálhatósága formálisan bizonyított Lean4-ben (`oftb_invertible`).
*   **Hatékonyság**: A Zig `@Vector` SIMD primitíveit alkalmazza 8-szélességű párhuzamos feldolgozáshoz.

#### 3.3 Tokenizáló: MGT (Morpheme-Guided Tokenizer)
Az `MGT` a folyamat belépési pontjaként szolgál. A szabványos BPE-vel ellentétben morfológiai dekompozíciót használ a nagymértékben ragozó nyelvek (mint a magyar) kezelésére az angollal együtt. A karakterláncokat `u32` azonosítókra képezi le, amelyeket aztán a `LearnedEmbedding` fogyaszt.
*   **Integráció**: A `LearnedEmbedding.forward` függvény ezeket a tokeneket egyetlen kontextus tenzorrá aggregálja.

#### 3.4 SSI: Structured Sequence Index és Ranker
Az `SSI` és a `Ranker` a folyamat „visszakereséssel augmentált" memóriájaként működnek. Míg az RSF az aktuális szekvenciát dolgozza fel, az SSI lehetővé teszi a kapcsolódó korábbi szekvenciák $O(\log N)$ keresését a neurális menet torzításához.
*   **Pontozás**: A `Ranker` N-gram és MinHash Jaccard hasonlóságot használ a leginkább releváns horgonyok kiválasztásához az aktuális kontextushoz.

---

### Végrehajtási logika: Előre és visszafelé irányuló menetek

A folyamat teljesen differenciálható. A `LearnedEmbedding` és az `RSFLayer` egyaránt szimmetrikus `backward` metódusokat valósít meg.

| Szakasz | Előre irányú metódus | Visszafelé irányuló metódus | Szerep |
| :--- | :--- | :--- | :--- |
| **Beágyazás** | `LearnedEmbedding.forward` | `LearnedEmbedding.backward` | Token-vektor leképezés |
| **Keverés** | `OFTB.forwardInPlace` | `OFTB.backwardInPlace` | Dimenzió-szélességű kölcsönhatás |
| **Csatolás** | `RSFLayer.forward` | `RSFLayer.backward` | Nem lineáris jellemzőkinyerés |

---

# 3.1 RSF processzor (Reversible Scatter Flow)

A **Reversible Scatter Flow (RSF)** a JAIDE architektúra elsődleges neurális feldolgozó motorja. A szabványos transformer blokkokkal ellentétben, amelyek önfigyelmet alkalmaznak, az RSF bijektív affin csatolórétegeket alkalmaz. Ez a tervezés biztosítja, hogy a transzformáció matematikailag invertálható legyen, lehetővé téve az $O(1)$ memória visszaterjesztést és a bemeneti állapotok pontos rekonstruálását a kimenetekből.

### RSF architektúra és csatolási mechanizmus

Az RSF rendszer magja az `RSFLayer`, amely affin csatolási mechanizmust valósít meg. A bemeneti tenzor két félre van felosztva; az egyik fél változatlan marad, és skálázási ($s$) és fordítási ($t$) paramétereket számít ki, amelyek a második felet transzformálják.

#### Adatfolyam: Affin csatolás
1.  **Felosztás**: A bemenet $x$ felosztódik $x_1$-re és $x_2$-re.
2.  **Transzformáció**:
    *   $s = \text{clip}(\text{LayerCore.s\_weight} \cdot x_1 + \text{LayerCore.s\_bias})$
    *   $t = \text{LayerCore.t\_weight} \cdot x_1 + \text{LayerCore.t\_bias}$
3.  **Kombinálás**: Az új állapot $y_2$ kiszámítása: $y_2 = x_2 \odot \exp(s) + t$.
4.  **Keverés**: Egy **OFTB (Orthogonal Fractal Transform Block)** keverési lépés következik az információáramlás biztosítására a particionált dimenziók között.

### LayerCore és súlyinicializálás

A `LayerCore` struktúra kezeli az egyes csatolórétegek tanulható paramétereit. Xavier inicializálást alkalmaz a jel varianciájának fenntartásához a mély visszafordítható halmozáson keresztül.

*   **Súlytenzor**:
    *   `s_weight`, `t_weight`: `[dim, dim]` alakú súlymátrixok.
    *   `s_bias`, `t_bias`: `[1, dim]` alakú torzításvektorok.
*   **Xavier inicializálás**: A súlyokat egyenletes eloszlásból mintavételezik a $\sqrt{6 / (\text{fan\_in} + \text{fan\_out})}$ határon belül.
*   **Vágási tartomány**: A numerikus instabilitás megelőzésére az affin transzformáció exponenciális tagjában az $s$ értékeket `clip_min` és `clip_max` között vágják (alapértelmezés: -5.0 és 5.0).

| Paraméter | Típus | Inicializálás | Szerep |
| :--- | :--- | :--- | :--- |
| `s_weight` | `Tensor` | Xavier Uniform | Meghatározza a skálázási tényezőt $s$ |
| `t_weight` | `Tensor` | Xavier Uniform | Meghatározza a fordítási tényezőt $t$ |
| `s_bias` | `Tensor` | Nullák | Torzítás a skálázáshoz |
| `t_bias` | `Tensor` | Nullák | Torzítás a fordításhoz |

### Előre irányú, inverz és visszafelé irányuló menetek

Az RSF architektúra három elsődleges működési módot támogat:

1.  **Előre irányú menet**: Kiszámítja a kimenetet a bemenetből. Ezt következtetés és tanítás során használják.
2.  **Inverz menet**: Rekonstruálja a bemenetet a kimenetből. Ez kritikus a „visszafordítható" tulajdonsághoz, lehetővé téve a modell számára, hogy $x$-et visszanyerje $y$-ból a közbenső aktivációk tárolása nélkül.
3.  **Visszafelé irányuló menet**: Kiszámítja a `LayerCore` súlyok gradienseit. Mivel a réteg visszafordítható, a visszafelé irányuló menet menet közben újraszámíthatja a bemeneti állapotot, jelentősen csökkentve a memóriafogyasztást.

### Hardveres gyorsítás és regiszter

Az RSF processzor több háttéren keresztül nagy teljesítményű végrehajtásra van tervezve:

*   **GPU gyorsítás**: Az `accel_interface.zig`-gel való integráció lehetővé teszi az RSF kernelek kiszervezését Futhark által generált C/CUDA kódra. Ez az útvonal akkor aktiválódik, amikor a modell GPU támogatással van inicializálva.
*   **Szálbiztos regiszter**: A `LayerCore` egy `std.Thread.RwLock`-ot alkalmaz annak biztosítására, hogy a súlyfrissítések és az előre irányuló menetek szálbiztosak legyenek az elosztott vagy többszálú tanítás során.
*   **Memóriakezelés**: Az RSF speciális `scratchAllocator`-t (egy `GeneralPurposeAllocator` által támogatva) használ ideiglenes pufferekhez a felosztási és összefűzési műveletek során a töredezettség minimalizálásához.

### Bináris formátum: RSF0

A perzisztenciát egy speciális bináris formátum kezeli (Mágikus: `RSF0`). A szerializáció tartalmazza:
1.  **Verzió fejléc**: `SAVE_VERSION` (jelenleg 4).
2.  **Metaadatok**: Dimenzió (`dim`) és rétegek száma (`num_layers`).
3.  **Réteg adatok**: Az `s_weight`, `t_weight`, `s_bias` és `t_bias` szekvenciális kiírása a halmozás minden rétegéhez.
4.  **Integritás**: A tenzor alakok és az értékek végességének érvényesítése a betöltési folyamat során.

### Benchmarking és teljesítmény

Az RSF implementáció átviteli sebességre van optimalizálva, különösen a visszafelé irányuló menetben. A benchmarkok stabil arányt mutatnak az előre és visszafelé irányuló menet ideje között, igazolva a gradiens számítás hatékonyságát a visszafordíthatóságon keresztül.

| Metrika | Kontextus |
| :--- | :--- |
| **Átviteli sebesség** | Elemek/mp |
| **Invertálhatóság** | 1e-4 tolerancia |
| **Memória** | O(1) visszaterjesztés |

---

# 3.2 OFTB: Ortogonális Fraktális Transzformációs Blokk

Az **Orthogonal Fractal Transform Block (OFTB)** egy speciális keverési művelet, amelyet a Reversible Scatter Flow (RSF) architektúrán belül használnak. Elsődleges célja bijektív, energiamegőrző keverés biztosítása egy csatolóréteg partíciói között, biztosítva, hogy az információ diffundáljon a jellemzőtérben anélkül, hogy elveszítené az $O(1)$ memória visszaterjesztés tulajdonságát. Haar-szerű fraktális transzformációt valósít meg, amelyről matematikailag bizonyított, hogy invertálható.

## Implementáció és adatfolyam

Az `OFTB` struktúra helyben kezeli a tenzorok transzformációját. Két egyenlő félre (partícióra) osztott tenzorra működik, pillangó-rotációt alkalmazva egy fraktális konstanssal skálázva.

### Kulcskomponensek
*   **FRACTAL_SCALE**: $1/\sqrt{2} \approx 0.7071067811865476$-ként definiálva. Ez a konstans biztosítja, hogy a transzformáció ortogonális legyen, megőrizve a bemeneti vektor $L_2$ normáját.
*   **forwardInPlace**: Alkalmazza az előre irányuló keverési műveletet:
    *   $x1_{new} = (x1 - x2) \times scale$
    *   $x2_{new} = (x1 + x2) \times scale$
*   **backwardInPlace**: Megfordítja a műveletet (vagy alkalmazza az adjungáltat a gradiens propagáláshoz):
    *   $g1_{new} = (g1 + g2) \times scale$
    *   $g2_{new} = (g2 - g1) \times scale$

### SIMD optimalizálás
Az implementáció a Zig `@Vector(8, f32)` típusát alkalmazza a pillangó-keverés SIMD utasításokkal (AVX/NEON) való végrehajtásához, ciklusonként 8 elemet feldolgozva.

## ScaleAlgebra és formális ellenőrzés

Az OFTB matematikai helyességét formálisan Lean4 segítségével ellenőrzik. A rendszer egy `ScaleAlgebra` struktúrát definiál, amely tartalmazza a transzformáció tökéletes invertálhatóságához szükséges axiómákat.

### ScaleAlgebra axiómák
A `ScaleAlgebra` definiálja az összeadás, kivonás és skálázás viselkedését, amelyek szükségesek az OFTB bizonyításokhoz:
*   **distrib_add/sub**: A szorzás disztributív tulajdonságai az összeadás/kivonás felett.
*   **add_sub_add**: $ (a - b) + (a + b) = 2a $.
*   **add_sub_sub**: $ (a + b) - (a - b) = 2b $.
*   **scale_property**: $ (2 \times scale) \times scale = 1 $. Ez az alapvető axióma, amely igazolja az $1/\sqrt{2}$ skálaként való használatát.

### Lean4 formális bizonyítások
A kódbázis teljes bizonyításokat tartalmaz a transzformáció invertálhatóságára:
*   **first_component_proof**: Bizonyítja, hogy az előre irányuló és majd visszafelé irányuló művelet alkalmazása az első partícióra visszaadja az eredeti $a$ értéket.
*   **second_component_proof**: Ugyanezt bizonyítja a második $b$ partícióra.
*   **oftb_invertible**: Egy magas szintű tétel, amely bizonyítja, hogy az összetett `oftb` és `oftb_rev` függvények inversei egymásnak egy `List F` felett.

## API referencia

### Struktúra: `OFTB`

| Függvény | Leírás |
| :--- | :--- |
| `init(d: usize)` | Inicializálja az OFTB-t egyetlen partíció dimenziójával. A tenzor teljes szélességének `2 * d`-nek kell lennie. |
| `forwardInPlace(x: *Tensor)` | Végrehajtja az előre irányuló Haar-szerű transzformációt a megadott tenzorra. |
| `backwardInPlace(grad: []f32)` | Végrehajtja az inverz transzformációt egy float szeletén (jellemzően gradiensek). |

### Nyilvános függvények
| Függvény | Leírás |
| :--- | :--- |
| `mixForward(oftb: OFTB, x: *Tensor)` | A `forwardInPlace` burkolója, amelyet az RSF rétegek használnak. |
| `mixBackward(oftb: OFTB, grad: []f32)` | A `backwardInPlace` burkolója, amelyet az RSF rétegek használnak. |

---

# 3.3 Tokenizáló: MGT (Morpheme-Guided Tokenizer)

A **Morpheme-Guided Tokenizer (MGT)** egy hibrid tokenizálási rendszer, amelyet a JAIDE architektúrához terveztek. Morfológiai dekompozíciót kombinál Byte Pair Encoding (BPE) és bájt szintű tartalék mechanizmussal. A szabványos szórész tokenizálókkal ellentétben az MGT a nyelvészetileg jelentős egységeket (előtagok, gyökök és utótagok) helyezi előtérbe a reprezentációs hatékonyságjavítása érdekében, különösen a morfológiailag gazdag nyelvek, mint a magyar esetében.

## Rendszerarchitektúra

Az MGT rendszer egy többlépéses folyamatként működik, amely a nyers szöveget az RSF processzorban használt `core_tensor.Tensor` struktúrákkal kompatibilis egész szám azonosítók sorozatává alakítja. Olyan szókincset tart fenn, amely karakterláncokat egyedi `u32` azonosítókra képez le, miközben nyomon követi az egyes morfológiai szerepeket.

### Kulcsfontosságú komponensek és adatstruktúrák

Az `MGT` struktúra több speciális hash-leképezést és listát kezel a gyors keresések és dekompozíció megkönnyítéséhez:

| Komponens | Típus | Cél |
| :--- | :--- | :--- |
| `token_to_id` | `StringHashMap(u32)` | Előre irányú leképezés szórészről/morfémáról azonosítóra |
| `id_to_token` | `AutoHashMap(u32, []const u8)` | Fordított leképezés dekódoláshoz |
| `prefixes` / `suffixes` | `StringHashMap(u32)` | Inicializálás során azonosított morfológiai egységek |
| `bpe_pairs` | `StringHashMap(BPEMerge)` | Tanult összevonási szabályok szórész-felosztáshoz |
| `anchors` | `StringHashMap(u64)` | Magas prioritású tokenek az SSI-ban való szekvencia-igazításhoz |
| `byte_token_ids` | `[256]?u32` | Tartalék leképezés egyedi bájtokhoz (0-255) |

## Morfológiai dekompozíció

Az MGT beépített támogatást tartalmaz az angol és a magyar morfológiához. Az `initMorphemes()` során a tokenizáló belső táblázatokat tölt fel közös nyelvészeti affixumokkal.

### Nyelvi támogatás
- **Angol**: Támogatja az olyan előtagokat, mint az "un-", "re-", "pre-" és az olyan utótagokat, mint az "-ing", "-ed", "-tion".
- **Magyar**: Kiterjedt agglutináló jellemzőket támogat, beleértve az igei előtagokat ("meg-", "el-", "ki-") és az esetragokat ("-ban", "-ben", "-nak", "-nek").

### A horgonyrendszer
A horgonyok speciális tokenek (az `MGT.anchors`-ban definiálva), amelyek rögzített pontokként szolgálnak az **SSI (Structured Sequence Index)** számára. Amikor a tokenizáló horgonnyal találkozik, `u64` azonosítót rendel hozzá, amelyet a `Ranker` és az `SSI` hasonlóság-pontozáshoz és visszakereséshez használ.

## Tokenizálási életciklus

A szövegből tenzorrá való átalakítás hierarchikus tartalék stratégiát követ:

1.  **Pontos egyezés**: Ellenőrzi, hogy az egész szó létezik-e a `token_to_id`-ban.
2.  **Morfémás felosztás**: Megkísérli leválasztani az ismert előtagokat és utótagokat a `sorted_prefix_keys` és `sorted_suffix_keys` alapján.
3.  **BPE szórészek**: Tanult összevonásokat alkalmaz a `bpe_pairs`-ből a maradék gyök dekompozíciójához.
4.  **Bájt tartalék**: Ha minden más sikertelen, a karakterláncot egyedi UTF-8 bájtokra bontja a `byte_token_ids` segítségével.

## Szókincs és szerializáció

Az MGT dinamikus szókincs-növekedést támogat a `max_vocab_size`-ig. Több inicializálási módszert biztosít a JAIDE memóriakezelési rendszerével való integrációhoz:

- **`initWithArena`**: `core_memory.ArenaAllocator`-t használ nagy sebességű, kötegelt tokenizáláshoz.
- **`initWithPool`**: `core_memory.PoolAllocator`-t használ rögzített méretű token objektumkezeléshez.
- **`initWithBuddy`**: `core_memory.BuddyAllocator`-t használ rugalmas kettő hatványú memóriablokkokhoz.

### Speciális tokenek
Az MGT az első négy azonosítót vezérlési folyamathoz foglalja le:
- `[PAD]` (0): Kitöltés kötegelt igazításhoz.
- `[UNK]` (1): Ismeretlen tokenek (ritkán használt a bájt tartalék miatt).
- `[BOS]` (2): Szekvencia kezdete.
- `[EOS]` (3): Szekvencia vége.

---

# 3.4 SSI: Strukturált Szekvenciaindex és Ranker

A **Structured Sequence Index (SSI)** és a **Ranker** a JAIDE architektúra visszakeresési és pontozási gerincét alkotják. Az SSI egy nagy teljesítményű 64-vödör hash-fa, amelyet $O(\log N)$ szekvencia-visszakeresésre terveztek, míg a Ranker többszempontú pontozást biztosít N-gram súlyok, Lokalitásérzékeny Hashelés (LSH) és horgonyközelség segítségével. Együttesen lehetővé teszik a rendszer számára a szekvenciák hatékony indexelését és rangsorolását visszakereséssel augmentált generáláshoz és szekvencia-érvényesítéshez.

## SSI: Strukturált Szekvenciaindex

Az `SSI` struktúra hierarchikus hash-fát valósít meg, ahol minden csomópont legfeljebb 64 vödröt tartalmaz (`bucket_count = 64`). `Segment` adatokat tárol, amelyek egy pozícióhoz, pontszámhoz és horgony-hashhez társított tokensorozatot képviselnek.

### Adatstruktúrák

Az SSI rekurzív `Node` struktúrát alkalmaz, amely mind az elágazást, mind a levélszintű tárolást ütközéskezeléssel támogatja.

*   **Segment**: A tárolás alapegysége, amely tartalmazza a token tömböt, a globális pozíciót és az előre kiszámított hasheket.
*   **Node**: Egy facsomópont, amely lehet elágazás (gyermek `Node` mutatók tömbjét tartalmazza) vagy levél (egy `Segment`-et és egy `CollisionNode` láncot tartalmaz).
*   **CollisionNode**: Egy láncolt lista, amelyet egy adott vödörben lévő hash-ütközések feloldásához használnak.

### Merkle-szerű hashelés
Az SSI Merkle-szerű hashelési sémát alkalmaz, ahol minden csomópont fenntart egy `hash` mezőt.
1.  **Levélcsomópontok**: A hash az elsődleges `Segment` és az összes `collision_chain`-beli szegmens halmozott `fullHash()`-e.
2.  **Elágazó csomópontok**: A hash az összes gyermekcsomópont hash-ének felhalmozása.
3.  **Konzisztencia**: A `refreshHash` függvényt a beillesztések során hívják meg a hash-frissítések felfele propagálásához.

## A Ranker

A `Ranker` osztály kifinomult pontozást biztosít tokensorozatokhoz. Több jelet kombinál: N-gram frekvenciát/súlyozást, Jaccard-hasonlóságot MinHash/LSH segítségével és térbeli horgonyközelséget.

### Pontozási komponensek
A szekvencia teljes pontszámát a `scoreSequence` és `scoreSequenceWithQuery` számítja ki a `RankerConfig`-ban definiált következő súlyok segítségével:

| Komponens | Súlyváltozó | Alapértelmezett érték | Leírás |
| :--- | :--- | :--- | :--- |
| **N-gram pontszám** | `ngram_weights` | $1/n$ csökkenés | Az SSI-ban talált összes alkotó n-gram pontszámainak összege. |
| **Diverzitás** | `DIVERSITY_WEIGHT` | 0.3 | Az egyedi tokenek aránya az összes tokenhez képest. |
| **Közelség** | `PROXIMITY_WEIGHT` | 0.3 | A szekvencia tokenjei és az SSI horgonyok közötti távolság. |
| **Átfedés** | `OVERLAP_WEIGHT` | 0.3 | Token-halmaz metszet az unión osztva a lekérdezéssel. |
| **Jaccard** | `JACCARD_WEIGHT` | 0.3 | MinHash-alapú Jaccard-hasonlóság becslés. |

### LSH és MinHash implementáció
A `Ranker` Lokalitásérzékeny Hashelést (LSH) valósít meg a Jaccard-hasonlóság becslésére kimerítő halmazösszehasonlítások nélkül.
1.  **Paraméterek**: `num_hash_functions * 2` paramétert generál (A és B) lineáris hasheléshez.
2.  **MinHash**: Minden $h_i(x) = (A_i \cdot x + B_i)$ hash-függvényhez megkeresi a minimális hash-értéket a szekvencia összes tokenjén.
3.  **Összehasonlítás**: A hasonlóságot a szekvencia és a lekérdezés között egyező MinHash-értékek arányával becsülik.

### Kulcsfüggvények és metódusok

**SSI kezelés**
*   `SSI.init(allocator)`: Üres SSI-t inicializál 6-os `max_height`-tal (64^6 potenciálisan címezhető vödörrel).
*   `SSI.insert(tokens, position, score)`: Horgony-hasht számít és rekurzívan beilleszti a szegmenst a fába.
*   `SSI.getSegment(token_hash)`: $O(\log N)$ keresést hajt végre egy szegmens token-hash alapján való visszakereséséhez.
*   `SSI.topK(query_tokens, k)`: Iterál a szegmenseken a `Ranker` kimenete alapján a $K$ legmagasabb pontszámú egyezés megtalálásához.

**Ranker kalibrálás**
*   `Ranker.init(allocator, num_ngrams, num_hash_funcs, seed)`: Súlytömböket foglal le és LSH paramétereket inicializál egy megadott seed és szorzók segítségével.
*   `Ranker.calibrate(samples, targets)`: Beállítja az `ngram_weights`-t egy alapvető `LEARNING_RATE` (0.01) segítségével a becsült pontszámok és a célpontszámok közötti hiba minimalizálásához.

**Segédprogramok**
*   `mixHash(state, value)`: Egy kiváló minőségű 64 bites hash-keverő a `0x9E3779B185EBCA87` konstans segítségével.
*   `bucketIndex(position)`: Egy 64 bites pozíciót 6 bites vödörindexre (0-63) képez le bit-eltolás és XOR-hajtogatás segítségével.

---

# 4. NSIR: Kvantum-Relációs Gráfrendszer

A **Non-linear Self-Similar Information Retrieval (NSIR)** rendszer a JAIDE v40 alapvető tudásreprezentációs és következtetési motorja. A hagyományos vektoros adatbázisoktól vagy statikus tudásgráfoktól eltérően az NSIR az információt dinamikus, önhasonló gráfként reprezentálja, ahol a csomópontok és élek kvantumállapotokkal (szuperpozíció, összefonódás) és fraktális tulajdonságokkal rendelkeznek. Ez lehetővé teszi a rendszer számára a nemlineáris következtetést és a többskálájú relációs integritás fenntartását összetett problémamegoldási feladatok során.

### Rendszerarchitektúra áttekintése

Az NSIR rendszer áthidalja a szakadékot az **RSF Processzor** nyers neurális aktivációi és a strukturált szimbolikus következtetés között. Egy alapvető gráfstruktúrából, egy hierarchikus következtetési vezénylőből és speciális kvantum-klasszikus szimulációs logikából áll.

### NSIR Mag: SelfSimilarRelationalGraph

A `SelfSimilarRelationalGraph` a tudástárolás elsődleges adatstruktúrája. `Node` és `Edge` objektumok gyűjteményét kezeli, ahol minden csomópont tartalmaz egy `Qubit`-et, amely a valószínűségi állapotát reprezentálja.

*   **Kvantumállapotok**: A csomópontok komplex értékű amplitúdókat használnak az információ szuperpozícióban való reprezentálásához.
*   **Él-minőségek**: A kapcsolatokat az `EdgeQuality` enum kategorizálja, a `superposition`-tól a `collapsed`-ig vagy `fractal`-ig.
*   **Topológia**: A gráf SHA-256 alapú topológia-hashelést és szomszédsági mátrix exportálást támogat a neurális integrációhoz.

### Következtetési Vezénylő és ESSO

A JAIDE-ban a következtetést optimalizálási problémának tekintik. A `ReasoningOrchestrator` kezeli egy "gondolat" életciklusát, a gráfot különböző `ThoughtLevel` fázisokon (lokális, globális és meta) keresztül fejleszti.

*   **Energiaminimalizálás**: A rendszer megkísérli megtalálni a stabil tudásállapotot egy gráfenergia-formula minimalizálásával.
*   **ESSO**: Az `EntangledStochasticSymmetryOptimizer` szimulált hűtést és szimmetria-detektálást alkalmaz a gráfban lévő ellentmondások feloldásához.

### Kvantumlogika és hardverintegráció

Az NSIR hidat biztosít a klasszikus számítás és a kvantumfeldolgozás között a `RelationalQuantumLogic` motoron keresztül.

*   **Szimuláció**: Egy nagy teljesítményű `QuantumCircuit` szimulátor kezeli az olyan kapukat, mint a `Hadamard`, `CNOT` és a speciális `FRACTAL_TRANSFORM`.
*   **Hardveres útvonal**: Az IBM Quantum Cloud-dal való integráció az `IBMQuantumClient` segítségével lehetővé teszi a rendszer számára, hogy összetett összefonódási eloszlásokat valódi QPU-kra szervezzen ki OpenQASM 2.0 segítségével.

### Támogató relációs alrendszerek

Az NSIR ökoszisztémát több segédkernel támogatja, amelyek az adatperzisztenciát, a jelfolyamot és az időbeli nyomon követést kezelik.

*   **ChaosCoreKernel**: Feladatütemezést és `ContentAddressableStorage` (CAS) kezelést végez a gráfcsomópontokhoz.
*   **CREV Pipeline**: Kezeli az új tudástripletták kinyerését, érvényesítését és integrálását a gráfba.
*   **TemporalGraph**: Nyomon követi a csomópontok és élek időbeli fejlődését, lehetővé téve a rendszer számára a következtetési állapot "visszatekerését".

---

# 4.1 NSIR Mag: SelfSimilarRelationalGraph

A `SelfSimilarRelationalGraph` a **Non-linear Self-Similar Information Retrieval (NSIR)** rendszer alapvető adatstruktúrája. A tudást hibrid kvantum-klasszikus gráfként reprezentálja, ahol a csomópontok kvantumállapot-információt tartalmaznak, az élek pedig relációs minőségeket, fraktális dimenziókat és összefonódási korrelációkat definiálnak. Ez a struktúra lehetővé teszi a JAIDE architektúra számára az összetett következtetést azáltal, hogy az információ-visszakeresést energiaminimalizálási problémának tekinti egy kvantum-relációs topológián.

### Alapvető adatentitások

A gráf négy elsődleges primitívből áll: `Node`, `Edge`, `Qubit` és `TwoQubit`.

| Entitás | Leírás |
| :--- | :--- |
| `Qubit` | Egyetlen qubit állapot két komplex együtthatóval ($\alpha, \beta$) ahol $|\alpha|^2 + |\beta|^2 = 1$. |
| `Node` | Klasszikus adattároló (azonosító, hasznos teher) egy `Qubit`-tel és globális fázissal párosítva. |
| `Edge` | Irányított kapcsolat két csomópont között, amelyet `EdgeQuality`, súly és komplex kvantumkorreláció jellemez. |
| `TwoQubit` | 4-dimenziós komplex vektor, amely két összefonódott csomópont együttes állapotát reprezentálja. |

#### EdgeQuality enum
Az éleket fizikai/információs koherenciájuk alapján kategorizálják, ami meghatározza, hogyan propagálnak a jelek a gráfon:
*   `superposition`: A kapcsolat több potenciális állapotban létezik.
*   `entangled`: A forráscsomópont állapota belsőleg kapcsolódik a célhoz.
*   `coherent`: Stabil, fázis-igazított kapcsolat.
*   `collapsed`: Egy "mért" kapcsolat, amely klasszikus állapotba esett.
*   `fractal`: Önhasonló kapcsolat, amely a gráf több skáláján átível.

### Kvantumműveletek és információkódolás

A gráf szabványos kvantumkapukat és mérési protokollokat támogat a csomópontokban tárolt információ manipulálásához.

#### Kapu alkalmazás
A kvantumkapukat egyedi csomópontokra alkalmazzák az `applyGate` metódus segítségével. A támogatott kapuk:
*   **Hadamard**: Szuperpozíciós állapotokat hoz létre.
*   **Pauli X/Y/Z**: Bit-flip és fázis-flip műveleteket hajt végre.

#### Mérés (Born-szabály)
A rendszer a **Born-szabályt** valósítja meg a kvantumállapotok klasszikus információvá való összeomlasztásához. Amikor a `measureNode` meghívódik, a rendszer kiszámítja a $|1\rangle$ állapot valószínűségét $|\beta|^2$ segítségével, és véletlenszám-generátort használ az eredmény meghatározásához.

#### Információkódolás SHA-256 segítségével
Az információ integritását és identitását hasheléssel tartják fenn. A `computeNodeHash` függvény SHA-256 kivonatot generál egy csomópont azonosítójából, adathasznos terhéből és aktuális qubit állapotából. Hasonlóan, a `computeTopologyHash` egyedi azonosítót hoz létre a teljes gráf struktúrájához az összes csomópont és él sorban való hashelésével.

### Gráftopológia és export

*   **Szomszédsági mátrix**: A `getAdjacencyMatrix` függvény exportálja a gráf kapcsolódási struktúráját egy `core_tensor.Tensor`-ba, ahol minden $(i, j)$ cella tartalmazza az $i$ és $j$ csomópont közötti él súlyát.
*   **Összefonódás nyomon követése**: A csomópontok közötti összefonódást egy dedikált `entanglements` leképezés kezeli, amely `TwoQubit` állapotokat tárol csomópont-azonosítók egyedi kombinációjával kulcsolva.

### Memória-tulajdonjog és életciklus

1.  **Foglalás**: A gráf `std.mem.Allocator`-t igényel az `init(allocator)` segítségével való inicializáláskor.
2.  **Karakterlánc-tulajdonjog**: A csomópontok és élek "tulajdonolják" azonosítójukat és adatkarakterláncaikat. Csomópont hozzáadásakor a gráf megduplázza a bemeneti karakterláncokat.
3.  **Deiniializálás**: A `deinit()` meghívása a gráfon az összes csomópont, él és kapcsolódó metaadat-leképezés kaszkádszerű felszabadítását váltja ki.
4.  **C API burkoló**: A nem-Zig nyelvekkel való integrációhoz a `GraphContext` struktúra `std.Thread.Mutex`-szel burkolja a gráfot a szálbiztos hozzáférés biztosítása érdekében.

---

# 4.2 Következtetési Vezénylő és ESSO

A **Reasoning Orchestrator** és az **Entangled Stochastic Symmetry Optimizer (ESSO)** a JAIDE architektúra magas szintű kognitív motorját alkotják. Míg az NSIR gráf biztosítja a strukturális tudásreprezentációt, a Vezénylő kezeli a gondolat áramlását hierarchikus fázisokon keresztül, az ESSO pedig elvégzi a gráfállapot tényleges optimalizálását az információs energia minimalizálásához és a látens szimmetriák felfedezéséhez.

### 1. Következtetési Vezénylő

A `ReasoningOrchestrator` hierarchikus következtetési folyamatot kezel. Koordinál a `SelfSimilarRelationalGraph`, az `EntangledStochasticSymmetryOptimizer` és a `ChaosCoreKernel` között, hogy a rendszert logikai konvergencia felé vezesse.

#### ThoughtLevel hierarchia
A következtetés három különálló `ThoughtLevel` fázisra van osztva:
1.  **Lokális**: Az azonnali szomszédokra és nagy frekvenciájú perturbációkra összpontosít a lokális ellentmondások feloldásához.
2.  **Globális**: A teljes gráftopológián működik a makroskálájú konzisztencia biztosítása érdekében.
3.  **Meta**: Magát a következtetési folyamatot elemzi, szimmetriamintákat azonosít és beállítja a `modulation_factor`-t.

#### Konvergencia és energiaminimalizálás
A vezénylő `ReasoningPhase` objektumokat követ nyomon a haladás figyeléséhez. A konvergenciát a `hasConverged`-ben detektálják a gráfenergia relatív változásának kiszámításával:
$$\Delta E = \frac{|E_{aktuális} - E_{előző}|}{\max(|E_{előző}|, 1.0)}$$

Ha $\Delta E$ a `convergence_threshold` alá esik, a fázis befejezettnek tekinthető.

### 2. Entangled Stochastic Symmetry Optimizer (ESSO)

Az `EntangledStochasticSymmetryOptimizer` egy speciális szimulált hűtési motor. Nem-konvex energiatájak optimalizálására tervezték a relációs gráfon belül strukturális szimmetriák detektálásával és megerősítésével.

#### Kulcsfontosságú optimalizálási paraméterek
*   **Kezdeti hőmérséklet**: `DEFAULT_INITIAL_TEMP` (1.0).
*   **Hűtési sebesség**: `DEFAULT_COOLING_RATE` (0.95).
*   **Újrafűtési küszöb**: `DEFAULT_REHEAT_THRESHOLD` (0.1).

#### Szimmetria-detektálás
Az ESSO `SymmetryGroup` mintákat keres, beleértve:
*   `reflection`
*   `rotation_90/180/270`
*   `translation`

Amikor szimmetriát detektálnak, az optimalizáló `SymmetryTransform`-ot alkalmaz a gráf perturbálásához oly módon, hogy megőrzi vagy fokozza azt a szimmetriát.

#### Perturbáció és visszagörgetés
Az `optimize` ciklus a következő lépéseket hajtja végre:
1.  **Perturbálás**: Csomópontsúlyok vagy élminőségek módosítása `perturb_edge_prob` és `perturb_node_prob` alapján.
2.  **Kiértékelés**: Az új energiaállapot kiszámítása.
3.  **Elfogadás/Elutasítás**: A Metropolis-Hastings kritérium alkalmazása. Ha elutasítják, az állapot visszagörgetésre kerül a `rollbackPerturbation` segítségével.
4.  **Hűtés**: A `temperature` csökkentése a `cooling_rate` segítségével.
5.  **Adaptív újrafűtés**: Ha az `acceptance_rate` túl alacsonyra esik, a rendszer "újrafűt" a hőmérséklet `reheat_factor`-ral való szorzásával a lokális minimumokból való kilépéshez.

### 3. Adatfolyam és integráció

| Jellemző | Vezénylő szerepe | ESSO szerepe |
| :--- | :--- | :--- |
| **Energia** | Definiálja a `target_energy`-t | Minimalizálja a `current_energy`-t |
| **Szimmetria** | Rögzíti a `pattern_captures`-t | Azonosítja a `SymmetryGroup`-ot |
| **Iteráció** | Kezeli az `outer_iterations`-t | Végrehajtja a `max_iterations`-t |
| **Kimenet** | Előállítja a `ReasoningResult`-ot | Frissíti az `OptimizationStatistics`-t |

#### Modulációs tényező
A következtetési folyamat végső kimenete a `modulation_factor`. Ezt a tényezőt a downstream következtetési folyamat használja az NSIR gráf relációs tudásának befolyásának skálázásához a nyers RSF tenzorkimenetekkel szemben.

---

# 4.3 Kvantumlogika és hardverintegráció

A Kvantumlogika és Hardverintegráció alrendszer biztosítja a JAIDE nemlineáris következtetésének számítási alapját. Magában foglal egy nagy hűségű lokális szimulációs motort (`RelationalQuantumLogic`), egy felhőbe integrált klienst a fizikai IBM Quantum hardverhez (`IBMQuantumClient`) és egy adapter réteget (`QuantumTaskAdapter`), amely dinamikusan irányítja a következtetési feladatokat a klasszikus és kvantum útvonalak között topológiai metrikák alapján.

## RelationalQuantumLogic szimulációs motor

A szimulációs motor egy állapotvektor-szimulátort valósít meg, amely képes kezelni a szabványos kvantumkapukat és a gráf-alapú tudásfeldolgozáshoz használt speciális relációs kapukat.

### Kvantumállapot reprezentáció
A `QuantumState` struktúra egyetlen qubitet reprezentál:
*   **Amplitúdók**: Komplex számok 2-elemű tömbje ($[2]\text{Complex}(f64)$).
*   **Fázis**: Skaláris érték, amely a relatív fázist reprezentálja.
*   **Összefonódási fok**: Egy metrika, amely a qubit korrelációját számszerűsíti a tágabb rendszerrel.

### Kapukészlet és implementáció
A motor a `LogicGate` enumban definiált különféle kapukat támogat:

| Kategória | Kapuk | Leírás |
| :--- | :--- | :--- |
| **Szabványos** | `HADAMARD`, `PAULI_X/Y/Z`, `PHASE` | Alapvető egyqubit-rotációk és bázisváltások. |
| **Többqubites** | `CNOT`, `TOFFOLI` | Összefonódás és vezérelt-NEM műveletek. |
| **Relációs** | `RELATIONAL_AND`, `OR`, `XOR`, `NOT` | NSIR gráfél-átmenetekre optimalizált logikai kapuk. |
| **Fraktális** | `FRACTAL_TRANSFORM` | Speciális operátor önhasonló állapottranszformációkhoz. |

### Mérés és összeomlás
A szimulátor mérési összeomlást valósít meg a `measure` függvényen keresztül. A Born-szabályt alkalmazza (a valószínűséget $|\alpha|^2$-ként számítva) és az állapotot egy bázisvektor ($|0\rangle$ vagy $|1\rangle$) alapján omlatja össze egy véletlenszerű minta alapján.

## IBM Quantum felhőintegráció

A JAIDE fizikai IBM Quantum hardverrel integrálódik az `IBMQuantumClient` segítségével. Ez a kliens kezeli a kvantumfeladatok életciklusát, az OpenQASM 2.0 generálástól a távoli végrehajtásig és az eredmény-visszakereséséig.

### Háttér specifikációk
Különböző IBM processzorok (Heron, Eagle, Falcon, Osprey, Condor) hardverjellemzői az `IBMBackendSpecs`-ben vannak definiálva, beleértve:
*   **T1/T2 relaxációs idők**: Átlag és szórás a dekoherencia modellezéséhez.
*   **Hibaarányok**: Leolvasási és ECR kapu hibaprofil.
*   **Qubit-számok**: 32-től (Szimulátor) 133-ig (Heron).

### Feladatbeküldési folyamat
1.  **Inicializálás**: Az `initWithCrn` konfigurálja a klienst API tokennel és Cloud Resource Name-mel (CRN).
2.  **Feladatbeküldés**: A `submitJobWithBackend` OpenQASM karakterláncot vesz, JSON-ra escape-eli és POST kérést küld az IBM Cloud API-nak.
3.  **Eredménylekérdezés**: A `getJobResult` lekéri a végrehajtási bitkarakterláncokat és számokat.

## Quantum Task Adapter

A `QuantumTaskAdapter` hídként működik a klasszikus `SelfSimilarRelationalGraph` (NSIR) és a kvantum végrehajtási háttérrendszerek között.

### Részgráf azonosítás
Az adapter elemzi az NSIR gráfot a kvantumfeldolgozásból hasznot húzó csomópontklaszterek azonosításához. Az `identifyQuantumSubgraphs` függvény `semanticClusterKey`-t használ — amelyet élminőség, fraktális dimenzió és kvantumkorreláció alkot — a kapcsolódó entitások `QuantumSubgraph`-ba csoportosításához.

### Végrehajtás-irányítás
Az adapter eldönti, hogy a `local_simulator`-t vagy az `IBMQuantumClient`-et használja-e az `isQuantumSuitable` ellenőrzés alapján, amely kiértékeli:
*   **Összefonódási küszöb**: Minimálisan szükséges `total_entanglement`.
*   **Fraktális küszöb**: Minimálisan szükséges `avg_fractal_dimension` (jellemzően > 1.5).

---

# 4.4 Támogató relációs alrendszerek

A Támogató Relációs Alrendszerek az NSIR rendszer segédinfrastruktúráját alkotják. Ezek a komponensek kezelik az alacsony szintű memóriakezelést Content Addressable Storage segítségével, a tudáskinyerést a CREV folyamaton keresztül, a jelterjedést a relációs gráfokon és a nagy teljesítményű vektorműveleteket.

## ChaosCoreKernel: CAS és feladatütemezés

A `ChaosCoreKernel` a relációs rendszer alapvető erőforrás-kezelőjeként szolgál. Content Addressable Storage (CAS) mechanizmust valósít meg, ahol az adatokat kriptográfiai hash-ük alapján, nem memóriamutatóval címzik, biztosítva az adatdeduplikációt és az integritást.

### Content Addressable Storage (CAS)
A memória `MemoryBlock` egységekben van kezelve. Minden blokkot `block_id` és `content_hash` azonosít. A blokkok több állapotban létezhetnek, beleértve az `allocated`, `entangled` vagy `migrating` állapotokat.

### Feladatütemezés és adatlokalitás
A kernel `TaskDescriptor` objektumok segítségével ütemezi a munkát. Adatlokalitásra optimalizál az `affinity_core` nyomon követésével a memóriablokkokhoz és a feladatok olyan magokhoz rendelésével, amelyek már rendelkeznek a szükséges adatfüggőségekkel.

## CREV Pipeline: Tudástriplett kinyerés

A CREV (Complex Relational Extraction and Validation) folyamat felelős a nyers bemenet tudástripletté (Alany-Reláció-Tárgy) való konvertálásáért, amelyek feltöltik a `SelfSimilarRelationalGraph`-ot.

### Kinyerési szakaszok
A folyamat lineáris szakaszsorozatban működik:
1.  **Tokenizálás**: Szöveg `WordToken` egységekre bontása.
2.  **Triplett kinyerés**: Relációk azonosítása `matchPatternMorphemeAware` segítségével.
3.  **Érvényesítés**: Triplett `confidence` és `EdgeQuality` értékelése.
4.  **Integráció**: Érvényesített tripletek összevonása a globális gráfba.
5.  **Indexelés**: Az FNDS fraktálfa frissítése visszakereséshez.

### Morfémaalapú egyeztetés
A szabványos regexszel ellentétben a CREV `stemWord`-öt használ morfológiai normalizáláshoz, lehetővé téve a rendszer számára, hogy a "running" mintát a "run" gyökhöz illessze a reláció-kinyerés során.

## SurpriseMemoryManager és SignalPropagation

A `SurpriseMemoryManager` újdonságalapú megtartási stratégiát valósít meg, míg a `SignalPropagationEngine` az információáramlást szimulálja a gráfon.

### Meglepetési metrikák
A rendszer `combined_surprise` pontszámot számít a következők alapján:
*   **Jaccard-különbözőség**: Tartalmalapú újdonság.
*   **Tartalomhash-távolság**: Kriptográfiai eltérés.
*   **Időbeli újdonság**: Az óta eltelt idő, hogy hasonló információt utoljára láttak.

### Jelterjedés
A `SignalPropagationEngine` `SignalState`-et mozgat az éleken. Minden jelnek van `amplitude`, `phase` és `frequency` értéke. Ahogy a jelek terjednek, `ActivationTrace`-t rögzítenek a csomópontokon, amelyet a következtetési motor a csomópontok fontosságának meghatározásához használ.

## TemporalGraph és FNDS fraktálfa

### Időbeli verziókezelés
A `TemporalGraph` lehetővé teszi a rendszer számára, hogy a tudásgráf állapotát a történelem bármely pontján tárolja és lekérdezze. `NodeVersion` és `EdgeVersion` struktúrákat tart fenn, amelyek `QuantumState` adatokat és időbélyegeket tartalmaznak.

### FNDS (Fractal Node Data Structure)
Az `FNDS` egy speciális fa, amelyet a relációs gráfon belüli minták indexelésére használnak. `FractalNodeData`-t alkalmaz, amely tartalmaz egy `fractal_signature`-t, amelyet a csomópont identitásának, adatainak, súlyának és skálájának hashelésével generálnak.

## VPU (Vector Processing Unit) és ZRuntime

### VPU SIMD gyorsítás
A VPU a Zig `@Vector` beépítettjeinek burkolóját biztosítja a `SimdVector` struktúrán keresztül. Szabványos műveleteket támogat, mint az `add`, `mul` és `fma` (Fused Multiply-Add), valamint geometriai műveleteket, mint a `normalize` és `magnitude` a nagy dimenziós beágyazás-manipulációhoz.

### ZRuntime végrehajtás
A `ZRuntime` a relációs műveletek végrehajtási környezete. `ExecutionHistoryEntry`-t követ nyomon minden művelethez, mint a `create_variable`, `entangle_variables` vagy `fractal_transform`. Ez teljes auditnyomvonalat biztosít a következtetési folyamathoz.

---

# 5. SFD Optimalizáló

A **Stochastic Fisher Diagonal (SFD)** optimalizáló egy nagy teljesítményű másodrendű optimalizálási motor, amelyet nagy méretű neurális hálózat tanításhoz terveztek. A Fisher Információs Mátrix diagonális közelítését alkalmazza görbülettudatos paraméterfrissítések biztosításához, jelentősen javítva a konvergencia sebességét az elsőrendű módszerekhez képest. Az implementáció fejlett funkciókat integrál, mint a KFAC blokk-közelítések, MARS variancia-csökkentés, Sophia/SOAP Hessian előkondicionálás és hardveres memóriakezelés B200 architektúrákhoz.

## Alapvető optimalizáló architektúra

Az SFD optimalizáló az első és másodrendű gradiens-momentumokat tartja fenn az adaptív tanulási sebességek kiszámításához. A szabványos Adam-tól eltérően az SFD Fisher Információ közelítést tartalmaz, amely a Hessian diagonálisával skálázódik, pontosabb geometriát biztosítva a veszteségtájhoz.

### Implementációs logika

| Komponens | Leírás | Kódentitás |
| :--- | :--- | :--- |
| **Momentum** | Elsőrendű gradiens mozgóátlag | `SFD.m` |
| **Fisher Diagonális** | Másodrendű diagonális közelítés | `SFD.v` |
| **Spektrális Normalizáló** | Szabályozza a súlyok Lipschitz-folytonosságát | `SpectralNormalizer` |
| **Variancia-csökkentő** | MARS (Moving Average Reset Strategy) | `MARS` |

## Vegyes pontosságú tanítás

Az SFD agresszív kvantálási stratégiákat támogat a memória-sávszélesség szűk keresztmetszetek minimalizálásához modern hardveren, mint az NVIDIA B200.

### Pontossági szintek
Az optimalizáló `quantizeValue` függvényt valósít meg, amely több formátumot támogat:
*   **FP4**: 4 bites lebegőpontos [-6.0, 6.0] tartománnyal, nemlineáris leképezéssel.
*   **FP8**: 8 bites lebegőpontos E4M3/E5M2-szerű jellemzőkkel, 448.0-nál levágva.
*   **FP16**: Szabványos félpontosság a súlyfrissítésekhez.
*   **FP32/FP64**: Szabványos pontosság az akkumulációs pufferekhez.

### Kvantálási benchmarkok

| Metrika | Érték |
| :--- | :--- |
| **FP4 átviteli sebesség** | ~10^8 elem/mp |
| **SpectralNorm gyorsítás** | ~4x (Ritka vs. Teljes) |

## Fejlett optimalizálási modulok

### Spektrális Normalizáló
A `SpectralNormalizer` biztosítja a tanítási folyamat stabilitását a súlymátrixok spektrális sugarának korlátozásával. A Power Iteration módszert alkalmazza a legnagyobb szinguláris érték becslésére.

*   **Teljes Power Iteration**: Kritikus fázisokban használják nagy pontossághoz (pl. 20 iteráció).
*   **Ritka Power Iteration**: Szabványos tanítási lépések során használják az overhead csökkentésére (pl. 5 iteráció).

### SophiaSOAP előkondicionálás
Az SFD Sophia-stílusú előkondicionálást integrál, amely a Hessian diagonálisát használja a négyzetgyök-gradiensek helyett. Ez lehetővé teszi az optimalizáló számára a veszteségtáj "lapos" irányainak hatékonyabb kezelését az Adam-hoz képest.

## Memória és perzisztencia

### B200 hardvertudatosság
Az optimalizáló `TensorFlags`-szel van tervezve a memória-lokalitás kezeléséhez B200 hardveren. Az olyan jelzők, mint az `in_tensor_memory` és `is_compressed`, meghatározzák, hogy egy tenzor nagy sávszélességű memóriában (HBM3e) van-e, vagy tömörített FP4/FP8 pufferként kell-e kezelni a kommunikáció során.

### Állapot-perzisztencia
Az optimalizáló állapotok (momentum és Fisher diagonális) bit-csomagolt formátumban vannak szerializálva az I/O overhead minimalizálásához.
*   **Jelzők bitté**: A `tensorFlagsToBits` a `TensorFlags`-t egyetlen `u8`-ra konvertálja.
*   **Bitek jelzővé**: A `tensorFlagsFromBits` visszaállítja az állapotot az ellenőrzőpont betöltése során.

---

# 6. Hardveres gyorsítás

A JAIDE többháttér-hardveres gyorsítási stratégiát alkalmaz a számításigényes feladatok — mint a tenzorműveletek, gráffeldolgozás és szekvencia-rangsorolás — speciális hardverre való kiszervezéséhez. Az architektúra nagy teljesítményű GPU kerneleket támogat Futhark segítségével, közvetlen memóriakezelést CUDA-n keresztül, hierarchikus munkaterhelés-leképezést a FractalLPU segítségével és egyéni hardverlogikát Clash RTL segítségével szintetizálva.

## Gyorsítási stratégia áttekintése

A gyorsítási réteg az `src/hw/accel/accel_interface.zig`-en keresztül van egységesítve, amely konzisztens interfészt biztosít az eszközkontextusok és a memória kezeléséhez. A rendszer szelektíven engedélyezi a GPU funkciókat fordítási időben a `gpu_enabled` jelző segítségével.

### 6.1 Futhark gyorsítási háttér
A JAIDE neurális folyamatának elsődleges számítási munkáslovai a **Futhark** háttér. Erősen optimalizált kerneleket biztosít a Reversible Scatter Flow (RSF) rétegekhez és a Stochastic Fisher Diagonal (SFD) optimalizálóhoz.

*   **Életciklus-kezelés**: A `FutharkContext` kezeli a Futhark futtatókörnyezet inicializálását, az eszközválasztást és a szinkronizálást.
*   **Kernel műveletek**: Tartalmazza az RSF rétegek előre és visszafelé irányuló meneteit, az OFTB pillangó-keverést és a gradiens-redukciót.
*   **Pontosság**: Kiterjedten alkalmaz `f16`-ot (félpontosság) a teljesítményért.

### 6.2 CUDA kötések és FractalLPU
A JAIDE közvetlenül kommunikál az NVIDIA hardverrel az alacsony szintű memóriakezeléshez és összetett gráf-alapú logikát hajt végre a **FractalLPU** (Logic Processing Unit) segítségével.

*   **CUDA kötések**: Közvetlen hozzáférést biztosít a `cudaHostAlloc`-hoz és a `cudaFreeHost`-hoz a rögzített memóriakezeléshez, biztosítva a nagy sávszélességű átviteleket a CPU és GPU között.
*   **FractalLPU**: Speciális absztrakció az NSIR gráf feldolgozásához. Négyfás `FractalTile` hierarchiát alkalmaz a gráfcsomópontok `ComputeUnit` erőforrásokra való leképezéséhez hash-ük és Hausdorff-dimenziójuk alapján.
*   **Végrehajtás**: `executeFixedPoint`-ot valósít meg koherencia-alapú végrehajtáshoz, kvantum-relációs logikát szimulálva a csempe-hierarchián.

### 6.3 RTL/FPGA szintézis (Clash)
A szekvencia-visszakeresés és rangsorolás maximális hatékonysága érdekében a JAIDE **Clash**-ben (egy Haskell-alapú HDL) írt hardverleírásokat tartalmaz. Ezek a komponensek FPGA bitfolyamokba vagy ASIC elrendezésekbe való szintézisre terveztek.

*   **MemoryArbiter**: Egy Mealy-gép, amely round-robin arbitrációs stratégiával kezeli a nagy sávszélességű memória-hozzáférést hardveres magokhoz.
*   **RankerCore**: A rangsorolási logika hardverszintetizálható verziója, amely közel azonnali hasonlóság-pontozást tesz lehetővé.
*   **SSISearch**: Hardveres gyorsítás a Structured Sequence Index számára, a vödör-alapú hash-fa keresést a CPU-ról kiszervezve.

---

# 6.1 Futhark gyorsítási háttér

A Futhark gyorsítási háttér nagy teljesítményű GPU kerneleket biztosít a JAIDE LLM számára, kifejezetten a Reversible Scatter Flow (RSF) architektúrát és a Stochastic Fisher Diagonal (SFD) optimalizálót célozva. A Futhark alkalmazásával a JAIDE adatpárhuzamos végrehajtást ér el CUDA, OpenCL és HIP háttérrendszereken, miközben fenntartja a neurális műveletek funkcionális, tisztán matematikai reprezentációját.

## Futhark kontextus életciklusa

A `FutharkContext` kezeli a Zig hoszt és a Futhark fordítóból generált C kód közötti interakciót.

*   **Inicializálás**: A kontextus a `futhark_context_config_new` és `futhark_context_new` segítségével jön létre. Ha a `gpu_enabled` igaz, specifikus hardverparamétereket konfigurál, mint a csoportméret (256), csoportok száma (128) és csempeméret (32).
*   **Szinkronizálás**: A `sync()` metódus meghívja a `futhark_context_sync`-et, hogy biztosítsa az összes aszinkron GPU-művelet befejezését, mielőtt a hoszt hozzáfér a memóriához.
*   **Tisztítás**: A `deinit()` törli a gyorsítótárakat és felszabadítja mind a kontextust, mind a konfigurációs objektumokat a memóriaszivárgás megelőzéséhez.

## Tenzortípus-kezelés

A háttér több pontossági szintet és adattípust támogat a teljesítmény és a pontosság egyensúlyozásához:

| Típus | Futhark reprezentáció | Zig burkoló | Cél |
| :--- | :--- | :--- | :--- |
| **f16** | `struct_futhark_f16_2d` | `FutharkArray2DF16` | Fő tanítási/következtetési pontosság RSF rétegekhez. |
| **f32** | `struct_futhark_f32_2d` | `FutharkArray2DF32` | Nagy pontosságú akkumuláció és Fisher-vágás. |
| **i64** | `struct_futhark_i64_1d` | `FutharkArray1DI64` | Permutációs indexek Scatter műveletekhez. |
| **u64** | `struct_futhark_u64_1d` | `FutharkArray1DU64` | Szekvencia-hashek SSI rangsoroláshoz. |

## RSF kernel architektúra

A Reversible Scatter Flow (RSF) implementáció előre és visszafelé irányuló kernelekre van osztva, félpontosságra (`f16`) optimalizálva.

### Előre irányuló menet (`rsf_forward`)
Az előre irányuló kernel affin csatolórétegeket valósít meg. A bemenetet két félre osztja ($x_1, x_2$), skálát és fordítást számít $x_2$-ből és transzformálja $x_1$-et.
*   **Skálázás**: `f16.exp`-et alkalmaz az $S$ hálózat kimenetén.
*   **Fordítás**: Hozzáadja a $T$ hálózat kimenetét a skálázott $x_1$-hez.

### Visszafelé irányuló menet (`rsf_backward_full`)
A visszafelé irányuló kernel monolitikus az adatlokalitás maximalizálásához. Egyszerre számítja a súlyok ($W_s, W_t$), torzítások ($b_s, b_t$) és a bemenet ($dx$) gradienseit.
*   **Gradiens-akkumuláció**: `loop`-ot alkalmaz `map2`-vel a gradiensek kötegen belüli akkumulálásához.
*   **Átlátszatlan tuple projekció**: A Futhark bejegyzések több tömböt adnak vissza egyetlen átlátszatlan tuple-ként (pl. `struct_futhark_opaque_tup9`), amelyeket aztán egyedi Zig tenzorokra vetítenek vissza.

## SFD optimalizáló kernelek

### Fisher-vágás és frissítés
*   **`clip_fisher`**: Spektrális vágást valósít meg a robbanó gradiensek megelőzéséhez a Fisher-információs értékek korlátozásával.
*   **`fisher_diagonal_update`**: Frissíti a Fisher-diagonális futó becslését egy csökkenési tényező és a négyzetgyök-gradiensek segítségével: $F_{t} = \text{decay} \cdot F_{t-1} + (1 - \text{decay}) \cdot g^2$.

### Súlyfrissítés (`sfd_update_half`)
Az `sfd_update_half` belépési pont elvégzi a tényleges súlybeállítást momentum és tanulási sebesség segítségével `f16` tenzorokon, minimalizálva a hoszt-eszköz átviteleket.

## OFTB és mátrixműveletek

*   **Csempézett Matmul**: A `matmul_tiled` megosztott memóriát figyelembe vevő mátrixszorzást valósít meg a $B$ mátrix transzponálásával az összefüggő memória-hozzáférés biztosításához.
*   **RSF Scatter**: Az `rsf_scatter` és `rsf_backward_scatter` a pillangó-szerű keverést valósítja meg az OFTB-ben, `reduce_by_index`-et alkalmazva a hatékony gradiens-szóráshoz.

## Optimalizálási stratégiák

### Félpontossági (f16) stratégia
A JAIDE `f16`-ot alkalmaz a tenzorműveletek többségéhez a hatékony memória-sávszélesség megduplázásához és a Tensor Core-ok kihasználásához. A stabilitás fenntartásához:
1.  **Vágás**: Az RSF skálák `clip_min` és `clip_max` között vannak vágva (jellemzően -5.0 és 5.0) az `exp` művelet előtt az `inf` értékek megelőzéséhez.
2.  **Biztonságos redukciók**: A veszteség és gradiensek redukciói `f32` belső akkumulációt alkalmaznak, mielőtt visszacastolnak `f16`-ra.

### Rögzített memória
A nagy sebességű hoszt-eszköz átvitelekhez a háttér `PinnedMemory`-t alkalmaz, amely a `cudaHostAlloc`-ot burkolja, hogy lapzárolt memóriát biztosítson, amelyhez a GPU DMA motor közvetlenül hozzáférhet.

---

# 6.2 CUDA kötések és FractalLPU

A JAIDE hardveres gyorsítási réteg közvetlen alacsony szintű vezérlést biztosít a GPU erőforrások felett CUDA kötéseken és egy speciális hierarchikus számítási modellen, a **FractalLPU**-n (Logical Processing Unit) keresztül. Míg a Futhark háttér kezeli a magas szintű tenzorműveleteket, a CUDA kötések és a FractalLPU kezelik az eszközmemóriát, a kernel-vezénylést és a nemlineáris gráfstruktúrák (NSIR) fizikai hardverre való leképezését.

## CUDA közvetlen kötések

A JAIDE közvetlen C-ABI kötéseket valósít meg a CUDA illesztőprogram és futtatókörnyezet API-hoz. Ezek a kötések megkerülik a magasabb szintű absztrakciókat, hogy pontos vezérlést biztosítsanak az aszinkron memória-átviteleken és a stream-kezelésen.

### Hibakezelés és kezelés
A rendszer a `cudaError_t` kódokat Zig `CudaError` hibakészletté fordítja a `toError` segítségével. Ez biztosítja, hogy a hardverszintű hibák a JAIDE szabványos hibakezelésén keresztül propagálódjanak.

### Kulcsfontosságú API leképezések

| Függvény | Kódentitás | Cél |
| :--- | :--- | :--- |
| **Eszközkezelés** | `cudaSetDevice`, `cudaGetDeviceCount` | Több-GPU kiválasztás és felsorolás. |
| **Memóriafoglalás** | `cudaMalloc`, `cudaHostAlloc` | Eszközmemória és rögzített hoszt-memória foglalása. |
| **Adatátvitel** | `cudaMemcpy`, `cudaMemcpyAsync` | Szinkron és aszinkron átvitelek hoszt és eszköz között. |
| **Szinkronizálás** | `cudaDeviceSynchronize`, `cudaStreamSynchronize` | Blokkolás a GPU feladatok vagy specifikus streamek befejezéséig. |
| **Életciklus** | `cudaStreamCreate`, `cudaStreamDestroy` | Végrehajtási streamek kezelése párhuzamos kernel-végrehajtáshoz. |

## FractalLPU: Hierarchikus számítási modell

A **FractalLPU** egy speciális architektúra, amelyet az NSIR gráf önhasonló struktúráinak fizikai számítási egységekre való leképezésére terveztek. A memóriát és a számítást `FractalTile` objektumok négyfájaként szervezi, egy specifikus Hausdorff-dimenzióval konfigurálva.

### FractalDimensionConfig
Az LPU viselkedését a `FractalDimensionConfig` szabályozza, amely definiálja:
*   `hausdorff_dim`: Szabályozza a hierarchia fraktális skálázását (alapértelmezés 1.5).
*   `box_counting_levels`: A csempe-négyfának maximális mélysége.
*   `min_tile_size` / `max_tile_size`: A memória-felosztás határai.
*   `coherence_threshold`: Minimálisan szükséges jelstabilitás a végrehajtáshoz.

### FractalTile implementáció
Egy `FractalTile`egy `FractalTile` az LPU számítási erőforrásainak térbeli partícióját reprezentálja. Minden csempe tartalmaz:
1. **Gyermekek**: Négyfás struktúra (`[]?*FractalTile`), amelyet a `subdivide()` hoz létre.
2. **Számítási egységek**: A csempéhez rendelt `ComputeUnit` struktúrák halmaza. Az egységek száma a csempe szintje alapján van meghatározva: `1 << level`.
3. **Összefonódási leképezés**: Egy hash-leképezés, amely SSRG csomóponthash-eket súlyokhoz társít.

### Végrehajtási logika: Fixpontos koherencia
Az LPU a `executeFixedPoint` segítségével végez számítást. Ez a művelet a bemeneti értékeket a csempe `coherence` tényezője alapján skálázza, amely 0.9-del csökken az alosztás minden szintjén.

## Terheléselosztás és erőforrás-leképezés

A ritka gráfstruktúrák leképezésekor a számítási hotspotok megelőzésére a `FractalTile` egy `balanceLoad` függvényt valósít meg.

1. **Munkaelosztás**: Amikor egy csomópontot a `mapSSRGNode` segítségével képeznek le, a célzott `ComputeUnit` a `node_hash % compute_units.len` segítségével kerül kiválasztásra.
2. **Telítési korlátozás**: A `balanceLoad` függvény kiszámítja az összes egység átlagos `pending_ops` értékét.
3. **Vágás**: Ha egy egység meghaladja a `load_balance_factor`-t (alapértelmezés: 2.0x az átlag), a `pending_ops` értéke csonkításra kerül a hardver leállásának megelőzéséhez.

### ComputeUnit struktúra
A `ComputeUnit` a hardveres végrehajtás levélszintű absztrakciója:
- `id`: Helyi azonosító a csempén belül.
- `base_addr`: A fizikai/virtuális memória eltolása az egység munkaterületéhez.
- `pending_ops`: Atomi-szerű számláló az egységhez rendelt feladatokhoz.

---

# 6.3 RTL/FPGA szintézis (Clash)

Ez a szakasz részletezi a JAIDE rendszer hardverleíró komponenseit, amelyek **Clash** segítségével vannak implementálva — egy Haskell-alapú funkcionális hardverleíró nyelv. Ezek a komponensek hardveres gyorsítást biztosítanak a memóriakezelés, a szekvencia-visszakeresés és a rangsorolás kritikus szűk keresztmetszeteihez.

A szintézisre kész modulok három elsődleges területre összpontosítanak:
1. **Memória-arbitráció**: Több kliens hozzáférésének kezelése megosztott erőforrásokhoz.
2. **RankerCore**: FPGA-optimalizált pontozási és rangsorolási logika.
3. **SSISearch**: Hardveresen gyorsított keresés a Structured Sequence Index-ben (SSI).

## Memóriakezelés: MemoryArbiter

A `MemoryArbiter` 4 kliens hozzáférését kezeli egyetlen memória-interfészhez round-robin ütemezési stratégiával. Mealy-gépként van implementálva, amely `ArbIdle` és `ArbServing` állapotok között vált.

### Arbitrátor állapotgép
Az arbitrátor `ArbIdle` állapotban marad, amíg kérést nem észlel a `findIndex isJust` segítségével. Hozzáférés megadásakor `ArbServing` állapotba vált a `ServiceCycles` (alapértelmezés: 4) által meghatározott rögzített ablakra.

| Állapot | Átmeneti feltétel | Művelet |
| :--- | :--- | :--- |
| `ArbIdle` | A `reqs` tartalmaz `Just` értéket | Hozzáférés megadása az első elérhető indexnek, átmenet `ArbServing`-be. |
| `ArbServing` | `cycles < ServiceCycles - 1` | Belső ciklusszámláló növelése. |
| `ArbServing` | `cycles >= ServiceCycles - 1` | Visszatérés `ArbIdle`-be. |

### Hardveres adatfolyam
Az arbitrátor `unbundle`-t és `mealy`-t használ a jelek szinkron feldolgozásához. A válaszokat `ClientID4` alapján szűrik az adatintegritás biztosítása érdekében a kliensek között.

## Rangsorolási logika: RankerCore

A `RankerCore` a JAIDE rangsorolási folyamat szintetizálható implementációját biztosítja. `finalScore`-t számít egy `baseScore` és egy kiszámított `positionBias` kombinálásával.

### Pontozási mechanizmus
A mag reciprok pozíciótorzítást valósít meg a szekvenciában később megjelenő elemek büntetésére.

$$FinalScore = BaseScore + \frac{PositionBiasScale}{SegmentPos + 1}$$

- **`positionBiasScale`**: 1000-re van beállítva.
- **`safeDiv`**: Megakadályozza a nullával való osztást a hardveres logikában.

### Ranker állapotkövetés
A `RankerState` nyomon követi a `lastQuery` hash-t. Ha az egymást követő kérések ugyanazt a hash-t osztják meg, a `stateCounter` (rang) növekszik; egyébként 1-re áll vissza.

## Szekvencia-indexelés: SSISearch

Az `SSISearch` modul hardveresen gyorsított bináris keresőfa (BST) bejárást valósít meg a Structured Sequence Index (SSI) számára. `HashKey64`-et keres egy `rootAddr`-tól kezdve.

### Keresési állapotgép
A keresőmotor 3 állapotú gépként van implementálva az aszinkron memória-lekérések kezelésére:
1. **`Idle`**: `SearchRequest`-re vár.
2. **`Fetching`**: Arra vár, hogy a memóriavezérlő visszaadjon egy `TreeNode`-ot.
3. **`Comparing`**: A `nodeKey` kiértékelése a `searchKey`-vel szemben.

### Korlátok és biztonság
- **`MaxSearchDepthConfig`**: 64 szintre van rögzítve a végtelen ciklusok megelőzésére hibás gráfokban.
- **`nullAddr`**: A 0 cím le van foglalva a leállításhoz.

## Entitásleképezés: Kódtól hardverig

| Rendszerkonceptus | Clash modul | Alapfüggvény / Típus |
| :--- | :--- | :--- |
| Memória-arbitráció | `MemoryArbiter` | `arbiterT` |
| Szekvencia-rangsorolás | `RankerCore` | `rankerT` |
| Hash-fa keresés | `SSISearch` | `ssiSearchT` |
| Kérésformátum | `RankerCore` | `RankRequest` |
| Indexcsomópont | `SSISearch` | `TreeNode` |

---

# 7. Elosztott tanítás

A JAIDE elosztott tanítása nagy teljesítményű, többcsomópontos skálázásra van tervezve az **NCCL** (NVIDIA Collective Communications Library) GPU szinkronizáláshoz és a **Futhark** gyorsított kernel-végrehajtáshoz való kombinálásával. A rendszer adatpárhuzamos megközelítést alkalmaz, ahol a modellsúlyok több GPU-n szinkronizálódnak, amelyet egy robusztus koordinációs réteg támogat, amely kezeli az eszközök életciklusát és a kollektív műveleteket.

### Rendszerarchitektúra

Az elosztott infrastruktúra két elsődleges komponensre épül: a `DistributedTrainer`-re, amely kezeli a tanítási ciklusokat és a modell állapotát, és a `GPUCoordinator`-ra, amely kezeli az alacsony szintű CUDA/NCCL primitíveket.

### 7.1 DistributedTrainer és GPUCoordinator

A **DistributedTrainer** a többcsomópontos munkaterhelések központi vezénylője. Rang-alapú súlyinicializálást kezel annak biztosítására, hogy minden csomópont szinkronizált állapotból induljon, és kezeli az ellenőrzőpontok szerializálását egy specifikus mágikus fejléccel (`0x4A414944`). Támogatja mind a szabványos tanítást a `trainEpoch` segítségével, mind a hibrid kvantum-klasszikus útvonalakat a `trainEpochHybrid` segítségével, amely VQE (Variational Quantum Eigensolver) veszteségfüggvényeket integrál.

A **GPUCoordinator** biztonságos Zig interfészt biztosít az NCCL-hez és a CUDA-hoz. Felelős:
- **Eszközkezelésért**: A megfelelő GPU kiválasztásáért a csomópont rangja alapján.
- **Kollektív műveletekért**: Az `allReduce`, `broadcast`, `allGather` és `reduceScatter` implementálásáért a gradiensek és súlyok szinkronizálásához.
- **Szinkronizálásért**: CUDA streamek kezeléséért és korlátok implementálásáért annak biztosítására, hogy a csomópontok szinkronban maradjanak a kritikus fázisokban.

### 7.2 Modal felhőtelepítés

A JAIDE speciális telepítési folyamatot tartalmaz a **Modal** GPU felhőhöz, lehetővé téve a gyors skálázást NVIDIA B200 vagy H100 GPU-k klasztereire. A telepítési szkript automatizálja egy nagy teljesítményű környezet felépítését, amely tartalmazza:
- **Futtatókörnyezet**: Egyéni Docker image CUDA 12.8.1 és Zig 0.14.1 verzióval.
- **Perzisztencia**: Modal Volumes a tanítási adatkészletek (gyakran HuggingFace-ről letöltve) és a tartós modell-ellenőrzőpontok tárolásához.
- **Végrehajtás**: A `jaide-distributed-futhark` bináris vezénylése a klaszteren.

### Kollektív műveletek folyamata

Egy tanítási lépés során az adatok a `GPUCoordinator` és az `NCCL` segítségével szinkronizálódnak a csomópontok között:
1. A `DistributedTrainer` kiszámítja a gradienseket (Futhark).
2. Meghívja a `GPUCoordinator.allReduce(gradients)`-t.
3. A koordinátor meghívja az `ncclAllReduce()`-t.
4. A szinkronizálás befejezése után az SFD optimalizáló frissítést hajt végre.
5. A `barrier()` biztosítja a csomópontok szinkronizálását.

---

# 7.1 DistributedTrainer és GPUCoordinator

A JAIDE v40 elosztott tanítási infrastruktúrája nagy teljesítményű, többGPU-s szinkronizációs réteget biztosít, amely az NVIDIA Collective Communications Library (NCCL) és a CUDA alapjaira épül. Kezeli az elosztott állapot életciklusát, a rang-alapú súlyinicializálástól a hibrid kvantum-klasszikus veszteségszámításig és a robusztus ellenőrzőpont-szerializálásig.

## GPUCoordinator: Eszköz- és kollektív kezelés

A `GPUCoordinator` a többGPU-s vezénylés alapvető komponense. Kezeli az eszközválasztást, a CUDA stream kezelést, és burkolókat biztosít az adatpárhuzamos tanításban használt NCCL kollektív műveletekhez.

### Implementáció és életciklus
A koordinátor inicializáláskor meghatározza a helyi eszközszámot és GPU-t rendel az aktuális folyamathoz a rangja alapján (`rank % local_device_count`). Dedikált `cuda_stream`-et hoz létre a nem blokkoló kollektív műveletekhez és `barrier_buffer`-t az eszközön a szinkronizációs primitívek implementálásához.

### Kulcsfontosságú kollektív műveletek
A `GPUCoordinator` több magas szintű metódust tesz elérhetővé, amelyek `nccl_bindings.zig` hívásokat burkolnak:

| Függvény | NCCL leképezés | Cél |
| :--- | :--- | :--- |
| `allReduce` | `ncclAllReduce` | Gradiensek vagy veszteségek aggregálása az összes rang között. |
| `broadcast` | `ncclBroadcast` | Súlyok szinkronizálása egy gyökér rangból (általában 0) az összes többire. |
| `allGather` | `ncclAllGather` | Adatok gyűjtése az összes rangból egyetlen pufferbe minden rangon. |
| `reduceScatter` | `ncclReduceScatter` | Adatok aggregálása és szegmensek szétszórása különböző rangokra. |
| `barrier` | `ncclAllReduce` (összeg) | Globális szinkronizációs pont implementálása dummy puffer segítségével. |

## DistributedTrainer: Tanítási logika és súlyszinkronizálás

A `DistributedTrainer` (és Futhark-gyorsított változata, a `DistributedTrainerFuthark`) kezeli a magas szintű tanítási ciklust, a súlyinicializálást és az NSIR kvantum-relációs gráf integrálását a veszteségfüggvénybe.

### Rang-alapú súlyinicializálás
Annak biztosítására, hogy minden rang azonos modellparaméterekkel induljon adatpárhuzamos beállításban, a tréner broadcast-ot hajt végre a 0. rangból.
1. Minden rang helyben inicializálja a súlyokat PRNG segítségével.
2. A 0. rang az igazság forrása.
3. A `GPUCoordinator.broadcast` meghívásra kerül, hogy felülírja a súlyokat az összes többi rangon a 0. rang értékeivel.

### Hibrid kvantum-klasszikus veszteség (VQE integráció)
A `trainEpochHybrid` függvény Variational Quantum Eigensolver (VQE) koncepciókat integrál. Klasszikus veszteséget számít (pl. keresztentrópia) és kiegészíti egy kvantumenergia-taggal, amelyet a `ReasoningOrchestrator`-ból nyernek.
- **Klasszikus útvonal**: Szabványos előre irányuló menet az `RSFLayer`-en keresztül.
- **Kvantum útvonal**: NSIR gráfenergia-minimalizálás az ESSO segítségével.
- **Aggregálás**: A kombinált veszteség szinkronizálódik a csomópontok között az `allReduce` segítségével.

### Ellenőrzőpont-szerializálás
A JAIDE specifikus bináris formátumot használ a modell perzisztenciájához, amelyet a `0x4A414944` mágikus szám azonosít ("JAID" ASCII-ban).
- **Struktúra**: Mágikus fejléc → Verzió → Modell dimenziók → Réteg súlyok → Optimalizáló állapot.
- **Konzisztencia**: Általában csak a 0. rang ír ellenőrzőpontokat a tartós tárolóba a fájlrendszer-versengés elkerülése érdekében.

## NCCL ID bootstrap /tmp-n keresztül

Elosztott környezetekben az NCCL egy `ncclUniqueId`-t igényel, amelyet meg kell osztani az összes résztvevő rang között a kommunikátor inicializálásához. A JAIDE fájlrendszer-alapú bootstrap mechanizmust valósít meg:
1. **0. rang**: Generálja az ID-t az `ncclGetUniqueId` segítségével és egy megosztott helyre írja (általában `/tmp/jaide.nccl.id`).
2. **Többi rang**: Lekérdezi a fájlrendszert, amíg az ID fájl meg nem jelenik, beolvassa, és az `ncclCommInitRank` meghívásához használja.

## Technikai összefoglaló táblázat

| Komponens | Felelősség | Kulcsfájl |
| :--- | :--- | :--- |
| `GPUCoordinator` | CUDA/NCCL életciklus és kollektívák | `gpu_coordinator.zig` |
| `DistributedTrainer` | Súlyszinkronizálás, hibrid veszteség, tanítási ciklus | `distributed_trainer.zig` |
| `DistributedTrainerFuthark` | Futhark-optimalizált elosztott tanítás | `distributed_trainer_futhark.zig` |
| `nccl_bindings` | Nyers FFI a CUDA és NCCL C API-khoz | `nccl_bindings.zig` |

---

# 7.2 Modal felhőtelepítés

A JAIDE v40 elosztott tanítási infrastruktúrája a [Modal](https://modal.com) platformot használja kiszolgáló nélküli GPU vezényléshez. Ez a rendszer lehetővé teszi a nagy teljesítményű tanítást NVIDIA B200 klasztereken tartós virtuális gépek kezelése nélkül. A telepítési folyamat automatizálja a környezet kiépítését, az adatok betöltését HuggingFace-ről és a Futhark-gyorsított elosztott tréner végrehajtását.

## Infrastruktúra specifikáció

A telepítés csúcskategóriás Blackwell-osztályú hardvert használ a Reversible Scatter Flow (RSF) architektúra memória- és számítási igényeinek kielégítésére.

| Komponens | Specifikáció |
| :--- | :--- |
| **GPU modell** | NVIDIA B200 (192GB VRAM) |
| **GPU szám** | 8 csomópontonként |
| **CPU erőforrások** | 64.0 kérés / 80.0 korlát |
| **Rendszermemória** | 256 GB (262144 MB) |
| **Ideiglenes lemez** | 3 TB (3145728 MB) |

### Tartós kötetek
A JAIDE két különálló Modal Volume-ot használ az adatok perzisztenciájához:
1. **`jaide-training-data`**: `/data`-ra csatolva. Nyers adatkészleteket és feldolgozott JSONL fájlokat tárol.
2. **`jaide-checkpoints`**: `/checkpoints`-ra csatolva. Modellsúlyokat (`.jaide40`), optimalizáló állapotokat és a gyorsítótárazott `jaide-distributed-futhark` binárist tárolja.

## Környezet és image felépítés

A tanítási környezet `modal.Image`-ként van definiálva, amely az `nvidia/cuda:12.8.1-devel-ubuntu24.04` alapján készül.

### Szoftvercsomag
- **CUDA Toolkit**: 12.8.1.
- **Zig fordító**: 0.14.1 (telepítve `/usr/local/bin/zig`-be).
- **NCCL**: `libnccl2` és `libnccl-dev` a többGPU-s kollektív műveletekhez.
- **Python függőségek**: `datasets`, `huggingface_hub` és `zstandard` az adatfolyamat kezeléséhez.

### Build gyorsítótárazási stratégia
Az indítási késleltetés minimalizálásához a rendszer forrás-hash-alapú gyorsítótárazási stratégiát alkalmaz:
1. SHA-256 hash kiszámítása az `src/` könyvtárból és a `build.zig`-ből.
2. Ha a hash megegyezik az ellenőrzőpont kötetben lévő `build_version.txt`-tel, a gyorsítótárazott bináris kerül felhasználásra.
3. Egyébként a szkript elindítja a `zig build distributed-futhark -Dgpu=true -Doptimize=ReleaseFast` parancsot.

## Elosztott tanítás életciklusa

### 1. Adatbetöltés
A `download_finephrase_to_jsonl` függvény streameli a `HuggingFaceFW/finephrase` adatkészletet (FAQ konfiguráció). Szövegmezőket (pl. "text", "content") nyer ki és `train.jsonl` fájlba írja a tartós kötetbe.

### 2. Feladattelepítés
A `ModalGPUClient` telepítési kérést küld a Modal API-nak.

### 3. Bináris végrehajtás: jaide-distributed-futhark
A konténer indítása után végrehajtja a `jaide-distributed-futhark` binárist. A belépési pont a következőket végzi:
- **Rang felfedezés**: Beolvassa a `WORLD_SIZE`-t és a `RANK`-ot a környezeti változókból.
- **NCCL bootstrapping**: A 0. rang generál egy `ncclUniqueId`-t és megosztja egy fájlon keresztül a `/tmp/jaide_nccl_id`-n (szinkronizálva a `.ready` fájl mintával).
- **Koordinátor inicializálás**: Inicializálja a `GPUCoordinator`-t a megosztott NCCL ID-vel.
- **Tréner beállítás**: Példányosítja a `DistributedTrainerFuthark`-ot f16 pontossági kernelekkel.

## Adatfolyam és kommunikáció

A tanítás során az adatok a tartós kötetből a GPU VRAM-ba áramlanak, míg a gradiensek szinkronizálódnak a 8 GPU-s csomóponton az NCCL segítségével.

### Tanítási lépés folyamata
1. **Adatbetöltés**: Minden rang betölti az adatkészlet egy részét a `/data/dataset/train.jsonl`-ből.
2. **Előre irányuló menet**: Az RSF rétegek feldolgozzák a tokeneket Futhark kernelekkel.
3. **Gradiens szinkronizálás**: A `GPUCoordinator` kezeli az `allReduce` műveleteket NVLink-en keresztül.
4. **Ellenőrzőpont mentés**: A 0. rang időszakosan menti a modell állapotát a `/checkpoints`-ba.

### Modal API kliens implementáció

| Függvény | Felelősség |
| :--- | :--- |
| `init` | Alapértelmezett GPU preferenciákat állít be `B300`-ra vagy `B200`-ra. |
| `deployTrainingJob` | Szerializálja a feladatparamétereket és POST kérést küld a `/v1/functions/deploy`-ra. |
| `getJobStatus` | Lekérdezi a Modal API-t egy `job_id` aktuális állapotáért. |
| `sendRequest` | Kezeli a Bearer token hitelesítést és a HTTP fejléc kezelést. |

---

# 8. Inference Server API

Az `InferenceServer` az elsődleges HTTP/1.1 interfész a JAIDE modellel való interakcióhoz éles környezetekben. Nagy teljesítményű, többszálú végrehajtási környezetet biztosít, amely a teljes neurális feldolgozási és következtetési folyamatot RESTful végpontok készletébe csomagolja.

### Szerver életciklusa és konfigurációja
A szerver az `InferenceServer.init` segítségével inicializálódik egy `ServerConfig` struktúra használatával. Ez a konfiguráció kezeli a kritikus működési paramétereket, mint a szálkészlet mérete, sebességkorlátok és kapcsolati időtúllépések.

A szerver életciklusa szabványos mintát követ:
1. **Inicializálás**: Erőforrások és belső állapot beállítása.
2. **Modell betöltése**: Az `RSFLayer` súlyok, az `MGT` szókincs és az `SSI` indexek betöltése a `loadModel` segítségével.
3. **Végrehajtás**: A `start()` meghívása a TCP kapcsolatok figyelésének megkezdéséhez a konfigurált hoston és porton.
4. **Leállítás**: Az összes neurális komponens és szálkészlet tiszta felszabadítása.

### Magas szintű kérésfolyam
A szerver szálkészletet alkalmaz az egyidejű kapcsolatok kezelésére, egy csúszóablakos `RateLimiter`-rel a visszaélések megelőzésére. Minden következtetési kérés átmegy a teljes JAIDE stacken, a nyers szövegtől a következtetés-vezérelt token-generálásig.

## REST API végpontok és kérés életciklusa
Az `InferenceServer` szabványos REST interfészt tesz elérhetővé az állapotfigyeléshez és a szöveggeneráláshoz. A kérések `InferenceRequest` objektumokká kerülnek elemzésre, az eredmények `InferenceResponse` JSON-ként kerülnek visszaadásra.

- **GET /v1/health**: Visszaadja a szerver állapotát és a modell metaadatait.
- **POST /v1/inference**: Az elsődleges végpont a szöveggeneráláshoz, egyéni `max_tokens` és beágyazás-visszakeresés támogatásával.
- **POST /v1/batch_inference**: Optimalizált végpont több prompt egyetlen vektorizált menetben való feldolgozásához.

## Inference folyamat belseje
A `handleInference` függvény vezényli a természetes nyelv strukturált következtetési térré való átalakítását. Ez a folyamat áthidalja a szakadékot a diszkrét tokenek és a kvantum-relációs gráfrendszer között.

A folyamat egyedi az `EntangledStochasticSymmetryOptimizer` (ESSO) következtetés közbeni használatában a valós idejű hierarchikus következtetés elvégzéséhez, biztosítva, hogy a generált tokenek konzisztensek legyenek a globális gráfenergia-állapottal.

---

# 8.1 REST API végpontok és kérés életciklusa

Az `InferenceServer` nagy teljesítményű HTTP/1.1 interfészt biztosít a JAIDE modellekkel való interakcióhoz. Kezeli egy következtetési kérés teljes életciklusát, a nyers hálózati bájtektől a token-generálásig és utófeldolgozásig, miközben biztonságot érvényesít sebességkorlátozással és párhuzamossági vezérlőkkel.

## Szerver architektúra és életciklus

A szerver `ServerConfig` struktúrával inicializálódik és az `InferenceServer` osztály kezeli. Szálkészlet-alapú párhuzamossági modellt alkalmaz több egyidejű kapcsolat kezelésére egy konfigurálható `max_connections` korláttal.

### Kulcsfontosságú szinkronizációs primitívek
- **`active_connections`**: Atomi számláló az egyidejű HTTP kérések nyomon követéséhez és korlátozásához.
- **`inference_mutex`**: Egy `Thread.Mutex`, amely védi a modell belső állapotát (mint az `NSIR` gráf és a `TemporalGraph`) az előre irányuló menet során a versenyhelyzetek megelőzéséhez.
- **`RateLimiter`**: Csúszóablakos implementáció, amely IP-cím alapján nyomon követi a kérések időbélyegeit.

## REST API végpontok

### 1. Állapotellenőrzés
**Végpont:** `GET /v1/health`
**Válasz:** `HealthResponse`

Visszaadja a szerver aktuális állapotát, beleértve, hogy be van-e töltve modell és az aktuális memóriahasználatot.

### 2. Egyedi következtetés
**Végpont:** `POST /v1/inference`
**Kérés törzse:** `InferenceRequest`

| Mező | Típus | Leírás |
| :--- | :--- | :--- |
| `text` | `string` | A modell bemeneti promptja. |
| `max_tokens` | `integer?` | Korlát a generált tokenekre (Max: 1 000 000). |
| `return_embeddings` | `boolean` | Ha igaz, visszaadja a végső rejtett állapotvektort. |

**Válasz törzse:** `InferenceResponse`
Tartalmazza a `tokens`-t (azonosítók tömbje), a `text`-et (dekódolt karakterlánc) és a `processing_time_ms`-t.

### 3. Kötegelt következtetés
**Végpont:** `POST /v1/batch_inference`
**Kérés törzse:** `InferenceRequest` tömb

Több promptot dolgoz fel párhuzamosan a `ServerConfig`-ban definiált `batch_size`-ig.

## Sebességkorlátozás és biztonság

A szerver **Csúszóablakos Sebességkorlátozót** valósít meg. `StringHashMap`-et tart fenn `RequestLog` struktúrákból, a kérelmező IP-címével kulcsolva.

### Implementációs részletek:
- **Ablakméret**: 60 másodpercre rögzítve.
- **Tárolás**: Az IP-címek megduplázódnak a `key_storage`-ba a memóriabiztonság biztosítása érdekében a szerver élettartama alatt.
- **Tisztítás**: Minden alkalommal, amikor a `checkAndRecord` meghívódik egy IP-re, a szerver végigiterál az IP időbélyegein és eltávolítja azokat, amelyek kívül esnek az aktuális 60 másodperces ablakon.

## Utófeldolgozás: `boostAboveMean`

Miután a modell nyers logit pontszámokat állít elő a potenciális következő tokenekhez, a szerver alkalmazza a `boostAboveMean` utófeldolgozási lépést. Ez az algoritmus szűri a kimeneti eloszlást a generálás minőségének javítása érdekében.

1. **Átlagszámítás**: Az átlagos pontszám kiszámítása a szókincsen.
2. **Küszöbölés**: Az átlagnál szignifikánsan magasabb pontszámú tokenek azonosítása.
3. **Erősítés**: Nemlineáris erősítés alkalmazása ezekre a "átlag feletti" jelöltekre a magas megbízhatóságú tokenek valószínűségének növelésére, miközben elnyomja a zajt az eloszlás hosszú farkából.

Ez a logika integrálva van a `handleInference` végső szakaszába, mielőtt az `MGT` tokenizáló visszadekódolja a tokeneket UTF-8 karakterlánccá.

---

# 8.2 Inference folyamat belseje

A JAIDE inference folyamat egy többlépéses folyamat, amely a természetes nyelvi bemenetet strukturált következtetéssé és azt követő token-generálássá alakítja. A szabványos transformer architektúráktól eltérően a JAIDE **Reversible Scatter Flow (RSF)** processzort alkalmaz, amelyet egy **Non-linear Self-Similar Information Retrieval (NSIR)** gráfrendszerrel párosít a hierarchikus következtetés elvégzéséhez az előre irányuló menet során.

## 1. Kéréskezelés és tokenizálás

### 1.1 MGT tokenizálás
A bemeneti szöveg először a **Morpheme-Guided Tokenizer (MGT)** által kerül feldolgozásra. Az MGT morfológiai egységekre bontja a bemenetet (előtagok, gyökök, utótagok) az egyszerű bájt-pár kódolások helyett.
- **Adatfolyam**: `[]const u8` (Szöveg) → `[]u32` (Token azonosítók).

### 1.2 Tanult beágyazás
A token azonosítók magas dimenziós vektorokra képeződnek le a `LearnedEmbedding` réteg segítségével. Ez előállítja a neurális processzor által használt kezdeti `Tensor` reprezentációt.

### 1.3 RSF réteg előre irányuló menete
A beágyazások `RSFLayer` blokkok sorozatán mennek keresztül. Ezek a blokkok affin csatolást és **OFTB (Orthogonal Fractal Transform Block)** keverést alkalmaznak a reprezentáció információveszteség nélküli transzformálásához, fenntartva az invertálhatóságot.

## 2. NSIR gráf kódolás és következtetés

Miután a neurális processzor latens reprezentációt generált, a folyamat "Neurális térből" "Relációs térbe" vált az **NSIR** rendszeren keresztül.

### 2.1 Gráfleképezés és FractalLPU
A latens tenzorok kódolódnak a `SelfSimilarRelationalGraph`-ba. Ezt a leképezést a `FractalLPU` gyorsítja, amely gráfcsomópontokat képez le hardveres számítási egységekre fraktális dimenziójuk alapján.

### 2.2 ESSO hierarchikus következtetés
A `ReasoningOrchestrator` kezeli a gráfállapot konvergenciáját három `ThoughtLevel` fázison keresztül: `local`, `global` és `meta`. Az **Entangled Stochastic Symmetry Optimizer (ESSO)**-t alkalmazza a gráf energiaállapotának minimalizálásához.

### 2.3 Időbeli és kvantum nyomon követés
A következtetés során a rendszer nyomon követi az állapotváltozásokat a `TemporalGraph` (verziókezelt csomópont/él állapotok) és a `QuantumState` (relációs kapcsolatok valószínűségi amplitúdói) segítségével.

### Inference logika folyamata (Neurálisból Relációsba)

| Szakasz | Komponens | Kódentitás | Fájlreferencia |
| :--- | :--- | :--- | :--- |
| **Bemenet** | MGT Tokenizáló | `MGT.tokenize` | `src/tokenizer/mgt.zig` |
| **Neurális** | RSF Processzor | `RSFLayer.forward` | `src/processor/rsf.zig` |
| **Leképezés** | Fractal LPU | `FractalLPU.map` | `src/hw/accel/fractal_lpu.zig` |
| **Relációs** | NSIR Gráf | `SelfSimilarRelationalGraph` | `src/core_relational/nsir_core.zig` |
| **Következtetés** | ESSO / Vezénylő | `ReasoningOrchestrator` | `src/core_relational/reasoning_orchestrator.zig` |

## 3. Jelterjedés és token-generálás

A következtetés konvergálása után a `SignalPropagationEngine` elosztja a végső aktivációs állapotokat vissza a hálózaton a kimeneti tokenek generálásához.

### 3.1 Jelterjedés
A `SignalPropagationEngine` frissíti a `SurpriseMemoryManager`-t a következtetési fázis során felfedezett új információk rögzítéséhez.

### 3.2 Ranker és TopK generálás
A `Ranker` feldolgozza a végső kimeneti eloszlást. `topKHeap`-et használ a legvalószínűbb következő tokenek kiválasztásához, amelyet a `ReasoningOrchestrator` által biztosított `modulation_factor` befolyásol.

### 3.3 SSI tartalék visszakeresés
Ha a neurális útvonal alacsony megbízhatóságú eredményeket produkál, a rendszer tartalék keresést hajt végre az **SSI (Structured Sequence Index)** segítségével. Ez egy 64-vödör hash-fa, amely hasonló korábbi szekvenciákat keres elő a generálás megalapozásához.

## 4. Végrehajtási futtatókörnyezet (ZRuntime)

A `ZRuntime` a relációs műveletek végrehajtási környezeteként szolgál. Nyomon követi a változók `ExecutionHistory`-ját, ahogy azok a következtetési folyamat által transzformálódnak.

- **Műveletkövetés**: `ExecutionAction`
- **Változókezelés**: `ZVariable`
- **Előzmény**: `ExecutionHistoryEntry`

A következtetés minden lépése (pl. `entangle_variables`, `fractal_transform`) nanoszekundumos időbélyeggel és eredményértékkel kerül rögzítésre, lehetővé téve az auditálhatóságot és a visszafordítható logika hibakeresését.

---

# 9. Biztonság, ellenőrzés és adatvédelem

A JAIDE többrétegű biztonsági architektúrát valósít meg, amelyet a modell következtetés integritásának, a tanítási adatok bizalmasságának és a rendszerműveletek formális helyességének biztosítására terveztek. Az architektúra Zero-Knowledge (ZK) bizonyítékokat kombinál az ellenőrizhető számításhoz, homomorf titkosítást az adatvédelmet megőrző elosztott tanításhoz, és formális biztonsági modelleket az információáramlás szabályozásához a `SelfSimilarRelationalGraph`-on belül.

## Többrétegű biztonsági architektúra

A biztonsági rendszert a `VerifiedInferenceEngine` vezényli, amely több speciális kriptográfiai és formális ellenőrzési alrendszert integrál.

Ellenőrizhető következtetési folyamat:
1. **Bemenet elkötelezettsége**: A bemenetek hashelve vannak a `CommitmentScheme` segítségével.
2. **Ellenőrzött végrehajtás**: A következtetés klasszikusan vagy a `ZKInferenceProver` segítségével kerül végrehajtásra.
3. **Adatvédelem megőrzése**: Differenciális adatvédelmi zaj kerül hozzáadásra a `DifferentialPrivacy` segítségével.
4. **Formális érvényesítés**: A gráfállapot-átmenetek ellenőrzésre kerülnek Bell-LaPadula és Biba korlátokkal szemben.

## ZK-SNARK ellenőrzött következtetés
A `VerifiedInferenceEngine` mechanizmust biztosít annak bizonyítására, hogy egy specifikus modellkimenet egy specifikus modellarchitektúra és súlykészlet által lett generálva, anélkül, hogy magát a súlykészletet felfedné.

- **Bizonyítékgenerálás**: `CircomProver`-t használ az `inference_trace.circom` áramkörök fordításához és `Groth16Proof` csomagok generálásához.
- **Tanú skálázás**: Az `InferenceWitness` fixpontos skálázást kezel a lebegőpontos neurális súlyok ZK áramkörökkel kompatibilis mezőelemekké való konvertálásához.
- **Ellenőrzés**: A `BatchVerifier` és a `ProofAggregator` lehetővé teszi több következtetési lépés hatékony érvényesítését Merkle-fa-alapú elkötelezettsége segítségével.

## Formális biztonsági bizonyítékok és adatkészlet adatvédelem
A JAIDE szigorú információáramlás-vezérlést érvényesít a relációs gráfon belül klasszikus biztonsági modellek segítségével.

- **Bell-LaPadula (Bizalmasság)**: Megakadályozza a "felfelé olvasást" és a "lefelé írást" a különböző `SecurityLevel` hozzárendelésű csomópontok között.
- **Biba (Integritás)**: Megakadályozza a "lefelé olvasást" és a "felfelé írást" annak biztosítására, hogy a magas integritású rendszerkomponensek (pl. `INTEGRITY_LEVEL_KERNEL`) ne legyenek megronthatók nem megbízható adatok által.
- **Homomorf titkosítás**: A `HomomorphicEncryption` modul Paillier titkosítást alkalmaz az elosztott tanítás lehetővé tételéhez obfuszkált adatkészleteken, biztosítva, hogy a nyers adatok privátok maradjanak még a súlyfrissítések során is.

## Biztonsági adatfolyam

Egy kérés a következő biztonsági rétegeken halad át, a kezdeti elkötelezettsége-től a végső ellenőrzött kimenetig:
1. Felhasználói kérés beküldése.
2. Bemeneti elkötelezettsége generálása (Blake3).
3. Tanú generálása (`InferenceWitness`).
4. Bizonyíték generálása (`Groth16Proof`).
5. Folyamat érvényesítése (Bell-LaPadula).
6. Differenciális adatvédelem alkalmazása.
7. `VerifiedResponse` + `ZKProofBundle` visszaadása.

### Biztonsági primitívek

| Primitív | Implementáció | Cél |
| :--- | :--- | :--- |
| **Hashelés** | `Sha256`, `Blake3` | Integritásellenőrzések és elkötelezettsége |
| **Egyenlőség** | `timingSafeEql` | Állandó idejű összehasonlítás az oldalsó csatornás támadások megelőzésére |
| **Hozzáférés-vezérlés** | Bitmaszk (READ/WRITE/EXEC) | Finomgranulált jogosultságkezelés |
| **Szintek** | 0 (Nyilvános) - 4 (Szigorúan titkos) | Rács-alapú biztonsági szintek |

---

# 9.1 ZK-SNARK ellenőrzött következtetés

A JAIDE ZK-SNARK Ellenőrzött Következtetési rendszere kriptográfiai folyamatot biztosít a modell végrehajtásának helyességének bizonyítására anélkül, hogy felfedné a mögöttes modellsúlyokat vagy bemeneti adatokat. Ez a `VerifiedInferenceEngine` segítségével valósul meg, amely vezényli a Groth16 bizonyítékok generálását Circom és SnarkJS segítségével, kezeli a fixpontos skálázást a neurális műveletekhez, és adatvédelmi funkciókat valósít meg, mint a Differenciális Adatvédelem és a Biztonságos Aggregálás.

### VerifiedInferenceEngine architektúra

A `VerifiedInferenceEngine` a ZK folyamat központi koordinátora. Kezeli a bizonyítékok életciklusát, a súlyinicializálástól a `ZKProofBundle` generálásáig.

- **Inicializálás**: A motor inicializálható ZK támogatással vagy anélkül az `init`, `initWithZKProofs` vagy `initWithSeed` segítségével.
- **Súlykezelés**: Kezeli a modellsúlyokat (kifejezetten RSF rétegekhez) a `layer_weights_s`-ben és a `layer_weights_t`-ben. A súlyok PRNG segítségével inicializálódnak, a beágyazási dimenzióval skálázva.
- **Elkötelezettsége séma**: `CommitmentScheme`-t (általában Blake3 vagy SHA-256) használ a bemenetek és kimenetek ujjlenyomatainak létrehozásához.

### ZK bizonyíték folyamat

A folyamat a **Groth16** bizonyítási rendszert alkalmazza a `CircomProver` segítségével.

#### 1. Tanú generálás és skálázás
A neurális hálózatok lebegőpontos számokkal működnek, de a ZK áramkörök véges mezőkön. A rendszer fixpontos skálázást alkalmaz, amelyet a `FIXED_POINT_SCALE()` (1 000 000) definiál.
- **InferenceWitness**: Egy struktúra, amely tartalmazza a bemeneteket, kimeneteket és közbenső állapotokat (aktivációkat) egész számokra skálázva.
- **Szerializálás**: A tanúk JSON-ra szerializálódnak a `snarkjs` általi bizonyítékgeneráláshoz.

#### 2. Circom áramkör: inference_trace.circom
Az áramkör egy RSF (Reversible Scatter Flow) réteg logikáját valósítja meg:
- **RSFLayerComputation**: Implementálja az affin csatolási mechanizmust, ahol a bemenet fele `s` és `t` súlyokkal transzformálódik.
- **Aktivációs függvények**: Taylor-sor közelítésekkel közelítve (Lineáris, Másodfokú és Harmadfokú együtthatók) az aritmetikai áramkörrel való kompatibilitás fenntartásához.
- **Poseidon hashelés**: Hatékony áramkörön belüli elkötelezettsége-hez használják a `PoseidonChain` segítségével.

#### 3. Bizonyítékgenerálás és aggregálás
- **ZKProofBundle**: Magában foglalja a `Groth16Proof`-ot (pi_a, pi_b, pi_c), a `PublicSignals`-t és egy ellenőrzési állapotot.
- **BatchVerifier**: Lehetővé teszi több bizonyíték egyidejű ellenőrzését az overhead csökkentéséhez.
- **ProofAggregator**: Merkle-fa struktúrát használ az egyedi következtetési bizonyítékok egyetlen gyökér bizonyítékba való aggregálásához.

### Adatvédelmi és biztonsági komponensek

| Komponens | Funkcionalitás | Implementációs részlet |
| :--- | :--- | :--- |
| **CommitmentScheme** | Adatintegritás | Blake3 és SHA-256 támogatása a bemenetek/kimenetek elkötelezettsége-hez. |
| **RangeProof** | Értékérvényesítés | Biztosítja, hogy a bemenetek egy specifikus bittartományon belül essenek az érték felfedése nélkül. |
| **MembershipProof** | Halmazba tartozás | Merkle-fákat használ annak bizonyítására, hogy egy érték létezik egy halmazban. |
| **DifferentialPrivacy** | Zajinjektálás | Laplace és Gauss zajt valósít meg a `DifferentialPrivacy` struktúrán keresztül. |
| **SecureAggregation** | Többfeles adatvédelem | Több résztvevő eredményeit aggregálja a `SecureAggregation` segítségével. |

#### Kulcsfontosságú függvények és metódusok
- **CircomProver.compileCircuit()**: Gyermekfolyamatot indít a `circom` fordító futtatásához.
- **CircomProver.generateProof()**: Végrehajtja az `snarkjs groth16 prove` parancsot.
- **VerifiedInferenceEngine.verifyBatch()**: Végigiterál a `stored_commitments`-en és ellenőrzi a kapcsolódó bizonyítékokat.
- **DifferentialPrivacy.applyGaussianNoise()**: Zajt ad egy tenzorhoz az `epsilon` és `delta` paraméterek alapján.

---

# 9.2 Formális biztonsági bizonyítékok és adatkészlet adatvédelem

Ez a szakasz részletezi a JAIDE-ba integrált formális ellenőrzési mechanizmusokat és adatvédelmet megőrző technológiákat. A rendszer klasszikus biztonsági modelleket (Bell-LaPadula és Biba) alkalmaz az információáramlás szabályozásához, típuselmélet alapokat használ a számítási helyesség biztosítására, és Paillier Homomorf Titkosítást valósít meg az elosztott tanítás lehetővé tételéhez obfuszkált adatkészleteken.

## Formális biztonsági modellek

A JAIDE a **Bell-LaPadula** modellt valósítja meg a bizalmassághoz és a **Biba** modellt az integritáshoz. Ezeket egy egységes biztonsági rács érvényesíti, amelyet a `security_proofs.zig`-ben definiálnak.

### Biztonsági és integritási szintek

| Modell | Szinttípus | Értékek (Alacsónytól Magasig) |
| :--- | :--- | :--- |
| **Bell-LaPadula** | `SecurityLevel` | `PUBLIC`, `INTERNAL`, `CONFIDENTIAL`, `SECRET`, `TOP_SECRET` |
| **Biba** | `IntegrityLevel` | `UNTRUSTED`, `USER`, `SYSTEM`, `KERNEL` |

### Formális érvényesítési szabályok
A `SecurityChecker` struktúra két elsődleges tulajdonsággal érvényesíti a műveleteket ezekkel a modellekkel szemben:
1. **Egyszerű biztonsági tulajdonság (Nem olvas felfelé):** Egy adott biztonsági szintű alany nem olvashat magasabb biztonsági szintű objektumot.
2. **Csillag tulajdonság (Nem ír lefelé):** Egy adott biztonsági szintű alany nem írhat alacsonyabb biztonsági szintű objektumba.

## Adatkészlet obfuszkáció és homomorf titkosítás

Az adatvédelmet megőrző elosztott tanítás támogatásához a JAIDE **Paillier Homomorf Titkosítást** alkalmaz. Ez lehetővé teszi a `DistributedTrainer` számára, hogy összeadásokat végezzen titkosított súlyokon és gradienseken a mögöttes adatok visszafejtése nélkül.

### Paillier implementáció
A `PaillierKeyPair` biztosítja a matematikai alapot, 128 bites prímeket generálva egy 256 bites $n$ modulusz és annak $n^2$ négyzete felépítéséhez.

A `HomomorphicEncryption` kulcsfüggvényei:
- `encrypt(m)`: Kiszámítja $c = g^m \cdot r^n \pmod{n^2}$-t.
- `addEncrypted(c1, c2)`: Kiszámítja $c_{sum} = c_1 \cdot c_2 \pmod{n^2}$-t, amely $m_1 + m_2$-re dekódol.
- `multiplyConstant(c, k)`: Kiszámítja $c_{prod} = c^k \pmod{n^2}$-t, amely $m \cdot k$-ra dekódol.

## Típuselmélet és biztonsági alapok

### Típuselmélet alapok
A `type_theory.zig` konstruktív típusrendszert valósít meg, beleértve a függő függvényeket (Pi típusok) és a függő párokat (Sigma típusok). Ez lehetővé teszi a JAIDE számára, hogy összetett invariánsokat típusokként reprezentáljon, ahol egy érvényes program ezen invariánsok bizonyítéka.

- **TypeKind**: Primitíveket definiál, mint a `QUANTUM_TYPE`, `IDENTITY` és `DEPENDENT_FUNCTION`.
- **Unifikáció**: A rendszer típusunifikációt végez annak biztosítására, hogy a `SelfSimilarRelationalGraph` csomópontjai közötti adatfolyamok megfeleljenek a várt sémáknak.

### Biztonsági korlátok
A `safety.zig` modul biztosítja a futásidejű korlátokat, amelyek megakadályozzák a közönséges kihasználási vektorokat, mint az egész szám túlcsordulások vagy mutató-igazítási hibák a biztonsági bizonyíték kiértékelése során.

- **`safeIntCast`**: Érvényesíti az előjelet és a bitszélességet a castolás előtt, visszaadva a `SafetyError.IntegerOverflow`-t vagy `Underflow`-t.
- **`safePtrCast`**: Biztosítja, hogy a mutatók nem nullák és helyesen igazítottak a célzott típushoz.
- **`SecureRng`**: Kettős forrású véletlenszám-generátor, amely kombinálja a `std.crypto.random`-ot egy tartalék lineáris kongruenciális generátorral a magas entrópiájú obfuszkációs igényekhez.

---

# 10. Tesztelés és benchmarking

A JAIDE kódbázis átfogó teljesítmény-benchmark és stresszteszt csomagot tartalmaz, amelyet az alapvető komponensek hatékonyságának és stabilitásának érvényesítésére terveztek, beleértve a Tenzorkönyvtárat, a Reversible Scatter Flow (RSF) processzort és a Stochastic Fisher Diagonal (SFD) optimalizálót. Ezeket az eszközöket teljesítmény-regressziók észlelésére, a visszafordítható rétegek matematikai invertálhatóságának ellenőrzésére és a referenciaszámlálási mechanizmusok szálbiztonságának biztosítására használják.

### Tenzorműveleti benchmarkok

A tenzor benchmarking infrastruktúra az alapvető elemenkénti műveletek és mátrixszorzások átviteli sebességét és késleltetését értékeli.

#### Mátrixszorzás
A `bench_matmul.zig` segédprogram méri a gyorsítótár-barát i-p-j mátrixszorzás implementáció teljesítményét különböző négyzetes mátrixméretekre. Az eredményeket GFLOPS-ban (Giga-Lebegőpontos Műveletek Másodpercenként) jelenti a hardverkihasználtság értékeléséhez.

| Méret | Metrika | Leírás |
| :--- | :--- | :--- |
| 128x128 | ms/iter | Késleltetés kis kötegfeldolgozáshoz. |
| 256x256 | ms/iter | Közbülső gyorsítótár teljesítmény. |
| 512x512 | GFLOPS | Átviteli sebesség szabványos rétegdimenziókhoz. |
| 1024x1024 | GFLOPS | Csúcs átviteli sebesség nagy méretű műveletekhez. |

#### Elemenkénti műveletek
A `bench_tensor_ops.zig` segédprogram a folytonos gyors útvonalat célozza az olyan műveletekhez, mint a `fill`, `add` és `mul`. Hatékony memória-sávszélességet számít GB/s-ban annak biztosítására, hogy a SIMD-optimalizált ciklusok telítik a memóriabuszt.

### RSF átviteli sebesség és invertálhatóság

Az RSF benchmark (`bench_rsf.zig`) kritikus a Reversible Scatter Flow paradigma teljesítményének érvényesítéséhez. Méri az előre és visszafelé irányuló menetek késleltetését.

Kulcsfontosságú teljesítménymutatók:
- **Átviteli sebesség**: Elemek/mp-ben mérve a konfigurált rétegszám és kötegméret alapján.
- **Visszafelé/Előre arány**: Az RSF rétegek O(1) memória visszaterjesztésre vannak tervezve; ez az arány figyeli az inverz menet overhead-jét az előre irányuló menethez képestaz előre irányuló menethez képest.
*   **Numerikus helyesség**: Minden benchmark futtatás a `verifyInvertible` hívásával zárul, amely ellenőrzi, hogy `forward(inverse(x)) == x` teljesül-e egy meghatározott tolerancián belül.

### SFD optimalizáló benchmarkok

A `bench_sfd.zig` segédprogram a Stochastic Fisher Diagonal optimalizáló speciális komponenseinek számítási overhead-jét értékeli: az FP4 kvantálást és a Spektrális Normalizálást.

1.  **FP4 kvantálás**: Méri a `quantizeFP4` logika átviteli sebességét. Ez elengedhetetlen a vegyes pontosságú tanítási útvonalak sebességének értékeléséhez.
2.  **Spektrális Normalizáló**: Összehasonlítja a „Teljes" és a „Ritka" power iteration teljesítményét. Ez lehetővé teszi a fejlesztők számára a `POWER_ITERS` konstansok hangolását a `SpectralNormalizer`-ben a matematikai stabilitás és a tanítási sebesség egyensúlyozásához.

### Tenzor referenciaszámlálás stresszteszt

A CoW (Copy-on-Write) és a referenciaszámlálási rendszer stabilitásának biztosítása érdekében többszálú környezetben a `stress_tensor_refcount.zig` nagy párhuzamossági műveleteket hajt végre megosztott `Tensor` objektumokon.

A teszt több szálat indít, amelyek egyidejűleg hívják a `retain()` és `release()` függvényeket egy tenzorkészleten. Atomi műveleteket használ annak ellenőrzésére, hogy minden tenzor végső referenciaszáma pontosan 1-re (a kezdeti tulajdonosra) tér vissza, miután az összes szál csatlakozott.

### Benchmarkok futtatása

A benchmarkok általában a Zig build rendszeren keresztül vagy az eredményül kapott tesztbinárisok futtatásával hajthatók végre.

| Benchmark | Parancs / Fájl | Fókusz |
| :--- | :--- | :--- |
| Mátrixszorzás | `src/tests/bench_matmul.zig` | CPU/SIMD MatMul hatékonyság. |
| RSF teljesítmény | `src/tests/bench_rsf.zig` | Előre/visszafelé elem-átviteli sebesség. |
| SFD komponensek | `src/tests/bench_sfd.zig` | Kvantálás és Spektrális Norma késleltetés. |
| Tenzorműveletek | `src/tests/bench_tensor_ops.zig` | Memória-sávszélesség elemenkénti műveletekhez. |
| Refcount stressz | `src/tests/stress_tensor_refcount.zig` | Atomi szálbiztonság és memóriaszivárgás. |

Minden benchmark fájl `GeneralPurposeAllocator`-t használ engedélyezett szivárgásdetektálással. Ha egy benchmark befejeződik, de memóriaszivárgást észlel, `RESULT: FAIL` kimenetet produkál.

---

# 11. Szószedet

Ez a szószedet meghatározza a JAIDE (v40) kódbázisra jellemző technikai terminológiát, matematikai primitíveket és szakterület-specifikus fogalmakat. A JAIDE a **Reversible Scatter Flow (RSF)** paradigmára épül, amely a hagyományos Transformer-alapú önfigyelmet bijektív csatolórétegekkel és kvantum-relációs gráf-alapú következtetéssel váltja fel.

---

## 1. Alapvető primitívek és RSF architektúra

### RSF (Reversible Scatter Flow)
A JAIDE alapvető architektúrális paradigmája. A nem invertálható önfigyelmet alkalmazó Transformerekkel ellentétben az RSF bijektív affin csatolórétegeket használ. Ez lehetővé teszi a hálózat matematikai megfordítását, $O(1)$ memóriakomplexitást biztosítva a visszaterjesztés során, mivel az aktivációk menet közben rekonstruálhatók a kimenetekből.

### LayerCore
A JAIDE egyetlen számítási primitívje. Minden RSF réteg pontosan egy `LayerCore` struktúrából áll, amely négy tanulható tenzort tartalmaz: `s_weight`, `t_weight`, `s_bias` és `t_bias`. Nem tartalmaz figyelemfejeket, MLP blokkokat vagy normalizálási rétegeket.

### Affin csatolás
A `forwardInPlace`-ben használt mechanizmus. A bemenetet két félre osztja ($x_1, x_2$). Az egyik felet a másik skálázásának és fordításának kiszámítására használja:
1.  $scale = \exp(\text{clip}(W_s \cdot x_2 + b_s))$
2.  $y_1 = x_1 \odot scale$
3.  $trans = W_t \cdot y_1 + b_t$
4.  $y_2 = x_2 + trans$

### OFTB (Orthogonal Fractal Transform Block)
Paraméter nélküli Haar-wavelet-szerű pillangó-keverési blokk, amelyet az RSF rétegek között használnak a globális információáramlás biztosítására. Lean4-ben formálisan bizonyított, hogy invertálható.

### Bijektivitás
Olyan tulajdonság, ahol minden előre irányuló menetnek pontos algebrai inverze van. A JAIDE-ban ezt a csatolási architektúra garantálja, biztosítva, hogy a mély feldolgozás során ne következzen be információösszeomlás.

---

## 2. NSIR: Kvantum-relációs tudás

### NSIR (Non-linear Self-Similar Information Retrieval)
A JAIDE gráf-alapú „következtetési" motorja. A tudást `SelfSimilarRelationalGraph`-ként reprezentálja, ahol a csomópontok kvantumállapotokat (`Qubit`) tartalmaznak, az élek pedig relációs „minőségeket" képviselnek.

### ESSO (Entangled Stochastic Symmetry Optimizer)
Szimulált hűtés alapú optimalizáló, amely minimalizálja az NSIR gráf „energiáját". Szimmetrikus mintákat és relációs konzisztenciát keres a tudásbázison belül.

### EdgeQuality
Egy enum, amely meghatározza az NSIR gráfban lévő kapcsolat kvantum/topológiai állapotát:
*   `superposition`: Kezdeti méretlen állapot.
*   `entangled`: Nagy korrelációjú függőség.
*   `coherent`: Stabil, fázis-zárolt kapcsolat.
*   `collapsed`: Mért/klasszikus állapot.
*   `fractal`: Önhasonló ismétlődő minta.

### ThoughtLevel
Meghatározza a `ReasoningOrchestrator` hatókörét. A fázisok `local` (csomópont-specifikus) szintről `global` (részgráf) szintre, majd `meta` (strukturális/absztrakt) következtetési szintre haladnak.

---

## 3. Indexelés és tokenizálás

### MGT (Morpheme-Guided Tokenizer)
Hibrid tokenizáló, amely morfológiai dekompozíciót (előtag, gyök, utótag) alkalmaz a tisztán statisztikai BPE helyett. Támogatja az angolt és a magyart, és közvetlenül integrálódik az SSI-val.

### SSI (Structured Sequence Index)
64-vödör hash-fa, amelyet $O(\log N)$ szekvenciaszegmens-visszakereséshez használnak. Merkle-szerű hashelést (`refreshHash`) alkalmaz az integritás fenntartásához, és ütközési láncokat támogat az átfedő hash-ekhez.

---

## 4. Hardver és gyorsítási primitívek

### FractalLPU (Logical Processing Unit)
Hardvertudatos leképezési rendszer, amely a számítást `FractalTile` objektumok négyfájába szervezi. Az NSIR gráfcsomópontokat specifikus `ComputeUnit` helyekre képezi le hash-ük alapján az adatlokalitás biztosítása érdekében.

### Futhark kernelek
A magas szintű GPU nyelv, amelyet az RSF primitívek implementálásához használnak. Az `rsf_scatter` kernel valósítja meg a pillangó-keverést, míg az `rsf_flow` kezeli az affin csatolást az eszközön.

---

## 5. Rendszerkonstansok és hibák

| Konstans / Hiba | Érték / Jelentés |
| :--- | :--- |
| `JAIDE_SUCCESS` | `0` |
| `BLOCK_ID_SIZE` | `16` |
| `bucket_width` | `6` (64 vödör) |
| `MemoryBlockState` | `free`, `allocated`, `entangled`, `migrating` |
| `EdgeQuality` | `superposition`, `entangled`, `coherent`, `collapsed`, `fractal` |
