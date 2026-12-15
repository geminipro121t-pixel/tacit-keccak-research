# Riset Optimasi Hashrate CUDA - Tacit Salt (Keccak-256 CREATE2/CREATE3) di RTX 5090

Tanggal: 2026-12-15 | Lokasi kerja: GPU server frp.gpu.ai:10762 (/tmp/k_exp/) | Semua pengukuran di server, tidak ada file di komputer lokal.

## 0. Ringkasan Eksekutif

| Mode | Baseline k.cu (warmed A-B-A) | k_best.cu (warmed A-B-A) | Naik |
|---|---|---|---|
| market | 6,858.18 MH/s (59C, 2797 MHz) -> 6,800.43 MH/s (64C, 2782 MHz) | 7,644.25 MH/s (61C, 2782 MHz) -> 7,599.17 MH/s (64C, 2767 MHz) | +798.74 MH/s (+11.75%) pada 64C |
| createx | 2,049.74 MH/s -> 2,049.31 MH/s (65C, 2760 MHz) | 2,488.48 MH/s (65C) -> 2,487.48 MH/s (66C, 2745 MHz) | +438.17 MH/s (+21.38%) |

- k_best.cu: sha256 e360408ec08b9408f805406ce99a154414286f02da7d74853a3a354a2aa200b3 (1439 baris).
- k_base.cu (k.cu produksi): sha256 90e2b5099b75005b6626deb884165d91c2b7655be9b14a39fd3b2c99a141ffad.
- Lolos --self-test (3 vektor Tacit), output HIT identik dengan baseline di semua uji deterministik (bagian 7).
- BELUM dipasang ke produksi (/root/packet_salt/k.cu di VPS tidak diubah). BELUM diuji kirim live ke server Tacit.
- Penting: klaim "31 GH/s" repo pfft-gpu-miner TIDAK terbukti (bagian 6).

## 1. Lingkungan & Metodologi

- GPU: NVIDIA GeForce RTX 5090 (170 SM, sm_120), power limit 500 W, driver 580.178.04, CUDA 12.8 (V12.8.93). nvcc -O3 -std=c++17 -arch=sm_120 (kecuali disebut lain).
- Harness: binary k.cu itu sendiri (flag --scheme market|createx --day 20802 --nonce-max 254 --min-bits 32 --busy-flag), konfigurasi default THREADS=128, BLOCKS=SM*15, STEPS=16 (market) / 512 (createx).
- Angka = rata-rata baris "RATE" setelah membuang 2 sampel pertama, 12 detik per run (n tertera di file lampiran). Suhu/clock diambil dengan nvidia-smi di akhir run.
- Bias suhu: run dingin (50-56C) boost ~2820-2835 MHz; run hangat (64-66C) ~2745-2782 MHz. Selisih ini bisa memberi beberapa persen. Karena itu perbandingan final memakai urutan base/best/base/best pada suhu hangat (bagian 5). Angka dari Batch 4A/4B/5 yang diambil di suhu berbeda TIDAK boleh dibandingkan lintas batch secara langsung.
- Semua kandidat dicek --self-test (vektor Tacit): SELF_TEST_CREATEX bits=46 addr=0x000000000002c7c073e6a9e401fe523478413cf1; SELF_TEST_MARKET_N0 bits=50 addr=0x00000000000027c5258505425f44b46e7232b418; SELF_TEST_MARKET_N151 bits=27 addr=0x0000001866669c1302493a7b3a724083d4dd360c.
- Validasi sisi server Tacit (worker/src/salt-pool.js di z0r0z/tacit): server menghitung ulang alamat sendiri dengan keccak_256 (@noble/hashes) untuk saltAddress (CreateX CREATE3) dan marketAddress (CREATE2 + RLP nonce+1); salt ditolak jika bits < minBits, hari bukan hari ini/kemarin, atau sudah pernah dihitung. Jadi output Keccak yang salah pasti ditolak.

## 2. Temuan Mekanisme (mengapa lebih cepat)

1. Hambatan utama RTX 5090 pada Keccak: daya (500 W) dan port integer. Mengurangi jumlah instruksi per hash menurunkan watt/hash, sehingga clock boost dan IPC naik bersamaan.
2. Riset subagent (sumber: NVIDIA forum/whitepaper/arXiv, tidak diuji sendiri): pada Blackwell sm_120, LOP3, SHF, PRMT berbagi Port-1 (half rate), IMAD/IADD64 lebih cepat. Profil SASS kernel baseline: ~1038 LOP3 + 444 SHF per kernel market.
3. Teknik yang terbukti menambah hashrate (diukur):
   - Factor-2 Bit-Interleaving (state 25 lane 64-bit -> 50 kata 32-bit even/odd, rotasi 64-bit jadi rotasi 32-bit/swap): market 6,787 -> ~7,300-7,400 MH/s.
   - Hoist Round-0 sparse (14 lane invarian terhadap nonce k dihitung sekali per outer loop).
   - Fused Theta lop3<0x96> untuk 10 kolom (compiler hanya melipat 5): body ronde 185 -> 180 instruksi SASS, +~143 MH/s.
   - Menghapus stack frame 24B di createx (pointer ke eval_bits_tail diganti return by value / record_createx_hit tanpa pointer): createx +~30 MH/s.
   - createx: Round-0 & Round-23 dipangkas (hanya lane yang dipakai), transfer langsung domain BI antar tahap (__funnelshift_r, __byte_perm), konversi BI dengan __byte_perm: createx 2,292 -> 2,500 MH/s.
   - market: gabung dua loop k (1..127 dan 128..254) jadi satu loop tunggal dengan satu salinan round 1..22 ter-unroll penuh (constexpr RC, 11 XOR Iota nol dibuang, 0 LDC): ukuran loop ~61.9 KB tetap muat; hasil terbaik pada suhu hangat.
   - Cap register lewat __launch_bounds__ (market 128 reg, createx 92 reg) tanpa flag -maxrregcount manual.
4. Teknik yang diuji dan TIDAK menolong (data di bagian 4): unroll 2/3/4/6/11/22 per ronde di BI loop, loop invarian pack_bi hoist saja, D_RC packed uint64, shf.l.wrap PTX, __byte_perm untuk rotasi 8/16/24, dopt/dlcm/vectorization flags, grid/threads (64/96/128/6800 blok), full unroll 24 ronde di dua loop (named_unroll), XKCP inplace32BI 4-ronde, cap register di bawah 112 untuk market.

## 3. Riwayat Eksperimen Singkat (market / createx, MH/s)

Semua angka dari file RATE; kolom suhu tertera di lampiran A (nama file = nama varian).

Fase 1 - Baseline & varian awal (A-B-A warm 65-66C):
- base (k.cu): 6,787.22 / 2,048.71 (dingin 50C: 6,911.18 / 2,079.80)
- v1_u4: 6,836.79 / 2,190.45; drc_u11: 6,866.50 / 2,223.18; v13_r0_hoist: 6,883.03 / 2,189.19
- v14_dual_ilp (159 reg): 6,886.68; cap128: 6,722.15; cap96 (spill 3.8 KB): 1,064.12 (spill parah)

Fase 2 - Bit-Interleaving:
- v11_bi_fix_u1 (112 reg, 0 spill): 7,388.23 / 2,246.17
- bi_u1_cap96: 7,368.56 / 2,248.28; cap104: 7,381.85; cap80: 7,259.23
- bi_u2 7,284.32; bi_u3 7,275.87; bi_u4 7,318.28; bi_u6 7,289.90; bi_u11 7,303.47; bi_u22 7,172.94; bi_nolut 7,297.44; bi_u1_inl 7,315.25
- bi_r0_hoist (140 reg): 7,397.23 / 2,229.42

Fase 3 - Batch 4A (hoist14 sebagai referensi, 56C): hoist14_base 7,473.69; cap128 7,436.82; cap112 7,418.83; hoist8 (128 reg) 7,421.70; hoist8_cap128 7,383.00; hoist8_cap96 7,306.35; eo64 7,365.60; dopt 7,408.26; dlcmca 7,406.20; vec 7,401.81; g6800 7,401.79; t96 7,394.39; t64 7,396.85. shfwrap gagal compile ("n" butuh konstanta).

Fase 4 - Perbaikan dari audit SASS (subagent): ref_hoist14 7,499.16; theta96 7,642.52; theta96_bicold (121 reg) 7,601.75; theta96_fix 7,642.18; rotl_shf 7,453.28; rotl_prmt 7,443.98. createx: ref 2,243.28 -> bicold 2,272.93 / fix 2,271.64.

Fase 5 - Batch 4B: fused_theta 7,609.26; fused_cap128 7,608.09; named_unroll 7,340.28; inplace4 (114 reg) 7,546.70; inplace4_c96 7,504.55; inplace4_c80 7,316.71; createx_opt: createx 2,499.90 / 2,504.98 (84 reg), c80 2,485.16, grid 6800 2,489.54; market 7,615.31 / 7,612.35.

Fase 6 - Batch 5 (market): fg_outer 7,613.17; fg_outer_c128 7,610.88; u2 7,537.75; u2_c128 7,493.72; merged_u2 7,509.99; merged_u4 7,467.89; merged_u22 7,594.08 (65C).
Warm ulang (66C): theta96 7,562.52 / 7,560.39; fg_outer 7,555.68; merged_u22 7,592.02; merged_u22_c128 7,593.57.
createx warm: createx_opt_84r 2,482.17 / 2,476.80; cx_u2 2,471.91; cx_u2_lb6 2,466.39; cx_unroll_lb5 2,490.14.

## 4. Catatan Penting hasil negatif / tidak terduga

- Hampir semua varian BI berada dalam kisaran +-1% satu sama lain; selisih kecil bisa berasal dari suhu/clock (sampai 50 MHz). Keputusan "juara" k_best bertumpu pada pengujian warm berulang di bagian 5, bukan satu run.
- Full unroll 24 ronde pada KEDUA loop (named_unroll, 25,720 instruksi) lebih lambat (-300 MH/s) karena beban I-cache; satu salinan 22 ronde (merged_u22) tidak.
- XKCP inplace32BI 4-ronde menurunkan register (114) tetapi SASS membengkak (2,408 -> 4,864) dan clock turun; kalah.
- sm_120a menghasilkan SASS identik dengan sm_120. sm_89 lebih hemat register (122 market / 79 createx).
- Lane complementing, bitslicing 32 hash/thread, interleaving faktor-4, penempatan nonce untuk datapath uniform: dianalisis subagent dan dinyatakan tidak menguntungkan di LOP3 GPU, tetapi TIDAK saya uji empiris dalam sesi ini. Statusnya: belum terbukti tidak berguna.

## 5. Verifikasi Warm Steady-State (hasil final)

Urutan run (15 detik/run, warm-up 15 detik sebelumnya): base_1, best_1, best256_1, base_2, best_2.

market: base_1 6,858.18 (59C, 2797) | best_1 7,644.25 (61C, 2782) | best256_1 7,630.50 (63C, 2767) | base_2 6,800.43 (64C, 2782) | best_2 7,599.17 (64C, 2767)
createx: base_1 2,049.74 (65C, 2760) | best_1 2,488.48 (65C, 2745) | best256_1 2,483.01 (66C, 2745) | base_2 2,049.31 (65C, 2760) | best_2 2,487.48 (66C, 2745)

Catatan jujur: pada market, base_1 terukur pada suhu lebih dingin (59C) dibanding best_2 (64C); perbandingan paling adil adalah base_2 (64C) vs best_2 (64C) = +798.74 MH/s (+11.75%). Run lain hanya satu kali per varian, bukan banyak pengulangan.

Kompilasi k_best.cu (nvcc -O3 -std=c++17, tanpa -maxrregcount):
- sm_120: grind_market_kernel (template MIN_GE_32 true/false) 128 reg, 0B stack, 0 spill; grind_createx_kernel 92 reg, 0B stack, 0 spill.
- sm_89: market 122 reg, createx 79 reg, 0B stack, 0 spill (hanya dikompilasi; TIDAK dijalankan/diukur di RTX 4090).

## 6. Audit Repo GPU Keccak Eksternal (diuji di RTX 5090, harness market yang sama)

| Implementasi (di-port ke harness) | Lolos --self-test | MH/s (suhu) |
|---|---|---|
| k_best.cu (kita) | Ya | 7,599-7,644 |
| tpruvot/ccminer cuda_keccak256.cu | Ya | 7,169.29 (63C) |
| epicblockchain/keccakminer keccak.cuh | Ya | 6,949.21 (62C); non-volatile asm 6,946.13 |
| k_base (k.cu produksi) | Ya | 6,789.84 (65C) |
| MrSpike63/vanity-eth-address block_permute | Ya | 6,545.98 (64C) |
| pfft-gpu-miner (port, konstanta diperbaiki) | TIDAK (CREATEX cnt=0) | 6,270.00 (60C) - tidak valid |
| hunjixin/keccak_cu (25 thread/warp, smem) | Cocok vektor 88B | 555.83 (63C) |

pfft-gpu-miner (klaim README "~31 GH/s RTX 5090"):
- Binary ASLI dijalankan dengan --target 000...0 (memaksa hitung penuh), 5.8 detik, 14.16 miliar hash: 2,443.4 MH/s (2.44 GH/s), bukan 31 GH/s. Dengan target mudah, program keluar 0.0 detik dan mencetak hashrate semu karena thread lain return lebih awal (atomicAdd early-exit) padahal host menambah seluruh batch ke total_checked.
- Konstanta Keccak salah: RC[17]=0x8000 (seharusnya 0x8000000000000080) dan, menurut subagent port (verifikasi CPU), RC[22]=0x1 (seharusnya 0x80000001). Uji saya sendiri: mengganti RC[17] saja di k_base membuat --self-test gagal total (cnt=0). Catatan koreksi: uji CPU digest-kosong yang saya jalankan di sesi ini membandingkan RC pfft dengan tabel RC 'standar' buatan saya sendiri yang ternyata salah (RC[17] dan RC[21] saya tulis tanpa bit teratas), sehingga hasil digest dari uji itu DIABAIKAN dan tidak dipakai sebagai bukti. Bukti yang sah hanya: (a) --self-test gagal saat RC[17] diganti, (b) verifikasi CPU subagent terhadap vektor Tacit CreateX #1.
- Port harness "pfft valid" tetap gagal self-test; penyebab belum tuntas ditelusuri, sehingga angka 6,270 tidak boleh dipakai sebagai kecepatan pfft yang valid.
- scripts/build.sh memakai -arch=sm_100 untuk RTX 5090 (seharusnya sm_120).

Repo lain (dibaca kodenya): hashcat m17800 ~6.38-6.40 GH/s di RTX 5090 (sumber benchmark pihak ketiga, tidak diukur sendiri); ERADICATE2, create2crunch, profanity2, create2-salt-miner, kecmatch-gpu, cuda-hashing-algos memakai uint64 standar tanpa bit-interleaving.

## 7. Kecocokan Output (k_base vs k_best) - harness deterministik

Prefix dikunci 0x1122334455, jumlah batch dibatasi, urutan HIT disortir lalu di-diff.
- market --min-bits 32 (jalur MIN_GE_32): base=2 best=2 diff=0
- market --min-bits 22: 1/1 diff=0; --min-bits 21: 2/2 diff=0; --min-bits 18: 27/27 diff=0
- createx --min-bits 28: 1/1 diff=0; --min-bits 16: 7/7 diff=0; --min-bits 19 dan 18: 0/0 (tidak ada hit pada rentang yang diuji; tidak informatif)
Keterbatasan: jumlah hit kecil; kesetaraan penuh dibuktikan lewat self-test + struktur kode yang sama, bukan pengujian ekstensif jutaan hit.

## 8. Risiko & Catatan Deploy

1. __launch_bounds__(128, N) pada k_best.cu: kernel TIDAK bisa diluncurkan dengan --threads > 128. miner.py memakai env SALT_THREADS jika diisi; tacit_vps_premine.py memakai THREADS=128 (aman). Jika perlu 256 thread gunakan k_best_256.cu (sha256 362f6818e5a2bb7736ba4a78660a9e91346d2a30ca0adece032b36b01a7a9ba7; market 7,630.50, createx 2,483.01 pada uji tunggal).
2. tacit_vps_premine.py menegaskan checksum k.cu (K_CU_SHA256, assert di baris ~293). Saat deploy, checksum itu dan blok kode terkait harus diperbarui bersamaan; remote_install*.sh memakai nvcc -arch=sm_${CC} -O3 -std=c++17 (kompatibel).
3. Belum diuji: kirim salt hasil k_best ke API Tacit nyata; kinerja di RTX 4090/GPU lain; stabilitas jangka panjang (berjam-jam); interaksi dengan --busy-flag pada fleet nyata.
4. Hashrate hanya salah satu faktor; peluang menemukan bit tinggi tetap acak (proporsional jumlah hash). Peningkatan +11.75% market / +21.38% createx berarti ~proporsional lebih banyak percobaan per detik, bukan jaminan hit lebih cepat per run.

## 9. File yang Disimpan

Di direktori ini (VPS /root/tacit_research/ dan GPU 10762 /tmp/k_exp/):
- report/RISET_OPTIMASI_KECCAK_TACIT_SALT.md (laporan ini) + lampiran A/B (data mentah otomatis di bawah)
- k_base.cu, k_best.cu, k_best_256.cu
- sass_audit/k_test_theta96_fix.cu (Fused Theta + tail by-value)
- b4b/k_b4b_createx_opt.cu (createx 84 reg)
- b5/k_b5_merged_u22.cu (market merged loop + full unroll 22 ronde)
- b5_cx/k_cx_unroll_lb5.cu (createx unroll 66 ronde)

Cara build: nvcc -O3 -std=c++17 -arch=sm_120 k_best.cu -o bin_best ; uji: ./bin_best --self-test --device 0 ; jalan: ./bin_best --device 0 --scheme market --day <hari UTC> --nonce-max 254 --min-bits 32 --busy-flag /dev/shm/tacit_gpu_busy


---

# LAMPIRAN A - Seluruh Hasil Benchmark Mentah (rata-rata RATE setelah buang 2 sampel awal)

## /tmp/k_exp

| file | avg MH/s | min | max | n |
|---|---:|---:|---:|---:|
| aba_base_createx.out | 2048.71 | 2046.66 | 2050.35 | 7 |
| aba_base_market.out | 6787.22 | 6784.34 | 6790.25 | 7 |
| aba_drc_u11_createx.out | 2223.18 | 2218.51 | 2226.64 | 7 |
| aba_drc_u11_market.out | 6866.50 | 6858.38 | 6873.30 | 7 |
| aba_v13_r0_hoist_createx.out | 2189.19 | 2184.77 | 2191.57 | 7 |
| aba_v13_r0_hoist_market.out | 6883.03 | 6873.38 | 6894.16 | 7 |
| aba_v1_u4_createx.out | 2190.45 | 2188.09 | 2192.31 | 7 |
| aba_v1_u4_market.out | 6836.79 | 6827.95 | 6844.90 | 7 |
| b4_hoist14_base_mkt.out | 7473.69 | 7465.45 | 7479.22 | 9 |
| b4_hoist14_cap112_mkt.out | 7418.83 | 7414.85 | 7425.45 | 9 |
| b4_hoist14_cap128_mkt.out | 7436.82 | 7425.65 | 7446.02 | 9 |
| b4_hoist8_cap128_mkt.out | 7383.00 | 7372.55 | 7395.21 | 9 |
| b4_hoist8_cap96_mkt.out | 7306.35 | 7299.10 | 7313.99 | 9 |
| b4_hoist8_mkt.out | 7421.70 | 7415.43 | 7428.72 | 9 |
| b4_hoist_dlcmca_mkt.out | 7406.20 | 7398.31 | 7414.78 | 9 |
| b4_hoist_dopt_mkt.out | 7408.26 | 7400.37 | 7418.73 | 9 |
| b4_hoist_eo64_mkt.out | 7365.60 | 7355.34 | 7373.66 | 9 |
| b4_hoist_g6800_mkt.out | 7401.79 | 7395.19 | 7407.09 | 9 |
| b4_hoist_t64_mkt.out | 7396.85 | 7389.16 | 7402.41 | 9 |
| b4_hoist_t96_mkt.out | 7394.39 | 7383.24 | 7402.63 | 9 |
| b4_hoist_vec_mkt.out | 7401.81 | 7388.36 | 7412.38 | 9 |
| base_createx.out | 2079.80 | 2079.22 | 2080.90 | 6 |
| base_market.out | 6911.18 | 6908.74 | 6913.38 | 6 |
| bi_grid.out | 7262.57 | 7258.84 | 7265.90 | 4 |
| bi_nolut_createx.out | 2231.06 | 2228.35 | 2233.33 | 7 |
| bi_nolut_market.out | 7297.44 | 7288.49 | 7308.37 | 8 |
| bi_r0_h_cap96_createx.out | 2226.27 | 2224.10 | 2227.40 | 7 |
| bi_r0_h_cap96_market.out | 7290.60 | 7287.12 | 7294.56 | 8 |
| bi_r0_hoist_createx.out | 2229.42 | 2227.08 | 2231.55 | 7 |
| bi_r0_hoist_market.out | 7397.23 | 7386.73 | 7407.09 | 8 |
| bi_u1_cap104_createx.out | 2235.34 | 2233.16 | 2237.88 | 7 |
| bi_u1_cap104_market.out | 7381.85 | 7372.05 | 7390.74 | 8 |
| bi_u1_cap80_createx.out | 2236.96 | 2233.92 | 2239.11 | 7 |
| bi_u1_cap80_market.out | 7259.23 | 7251.67 | 7265.92 | 8 |
| bi_u1_cap96_createx.out | 2248.28 | 2246.89 | 2250.66 | 7 |
| bi_u1_cap96_market.out | 7368.56 | 7361.23 | 7377.14 | 8 |
| bi_u1_inl_createx.out | 2219.25 | 2217.64 | 2220.43 | 7 |
| bi_u1_inl_market.out | 7315.25 | 7307.75 | 7324.48 | 8 |
| bi_u2_createx.out | 2218.31 | 2216.83 | 2219.91 | 7 |
| bi_u2_market.out | 7284.32 | 7278.36 | 7290.53 | 8 |
| bi_u3_createx.out | 2217.80 | 2215.51 | 2219.21 | 7 |
| bi_u3_market.out | 7275.87 | 7259.55 | 7286.08 | 8 |
| bi_u6_createx.out | 2218.21 | 2216.32 | 2219.27 | 7 |
| bi_u6_market.out | 7289.90 | 7278.12 | 7298.95 | 8 |
| drc_u11_createx.out | 2242.73 | 2241.18 | 2244.41 | 6 |
| drc_u11_inltail_createx.out | 2235.80 | 2234.62 | 2237.88 | 6 |
| drc_u11_inltail_market.out | 6909.16 | 6905.76 | 6912.02 | 6 |
| drc_u11_market.out | 6917.50 | 6914.59 | 6921.98 | 6 |
| drc_u4_cap96_createx.out | 2193.42 | 2192.06 | 2194.71 | 6 |
| drc_u4_cap96_market.out | 6802.24 | 6792.18 | 6813.19 | 6 |
| final_base_1_createx.out | 2049.74 | 2047.51 | 2050.73 | 12 |
| final_base_1_market.out | 6858.18 | 6850.50 | 6865.12 | 10 |
| final_base_2_createx.out | 2049.31 | 2048.18 | 2050.49 | 12 |
| final_base_2_market.out | 6800.43 | 6794.69 | 6807.13 | 10 |
| final_best256_1_createx.out | 2483.01 | 2481.25 | 2485.06 | 12 |
| final_best256_1_market.out | 7630.50 | 7613.32 | 7636.43 | 12 |
| final_best_1_createx.out | 2488.48 | 2487.17 | 2490.57 | 12 |
| final_best_1_market.out | 7644.25 | 7637.71 | 7649.15 | 12 |
| final_best_2_createx.out | 2487.48 | 2484.67 | 2489.97 | 12 |
| final_best_2_market.out | 7599.17 | 7595.04 | 7604.78 | 12 |
| v11_bi_fix_u11_createx.out | 2221.14 | 2219.76 | 2221.79 | 7 |
| v11_bi_fix_u11_market.out | 7303.47 | 7291.38 | 7309.98 | 8 |
| v11_bi_fix_u1_createx.out | 2246.17 | 2244.03 | 2249.76 | 7 |
| v11_bi_fix_u1_market.out | 7388.23 | 7384.49 | 7394.01 | 8 |
| v11_bi_fix_u22_createx.out | 2208.97 | 2207.05 | 2210.38 | 7 |
| v11_bi_fix_u22_market.out | 7172.94 | 7146.69 | 7211.68 | 7 |
| v11_bi_fix_u4_cap96_createx.out | 2220.92 | 2218.38 | 2222.78 | 7 |
| v11_bi_fix_u4_cap96_market.out | 7276.67 | 7268.41 | 7285.29 | 8 |
| v11_bi_fix_u4_createx.out | 2230.96 | 2230.35 | 2231.64 | 7 |
| v11_bi_fix_u4_market.out | 7318.28 | 7311.72 | 7323.29 | 8 |
| v12_u32_prmt_cap96_createx.out | 2192.34 | 2191.50 | 2193.40 | 6 |
| v12_u32_prmt_cap96_market.out | 6896.09 | 6885.44 | 6905.69 | 6 |
| v12_u32_prmt_createx.out | 2202.08 | 2201.28 | 2202.88 | 6 |
| v12_u32_prmt_market.out | 6903.68 | 6899.30 | 6910.26 | 6 |
| v12_u32_prmt_u11_createx.out | 2230.95 | 2229.19 | 2233.62 | 6 |
| v12_u32_prmt_u11_market.out | 6904.83 | 6898.95 | 6914.96 | 6 |
| v13_r0_hoist_createx.out | 2193.55 | 2191.07 | 2195.16 | 6 |
| v13_r0_hoist_market.out | 6916.62 | 6910.01 | 6928.00 | 6 |
| v13_r0_hoist_u11_createx.out | 2228.21 | 2226.24 | 2229.35 | 6 |
| v13_r0_hoist_u11_market.out | 6901.42 | 6894.77 | 6912.57 | 6 |
| v14_dual_ilp_cap128_createx.out | 2177.83 | 2175.62 | 2179.47 | 6 |
| v14_dual_ilp_cap128_market.out | 6721.85 | 6716.78 | 6731.27 | 6 |
| v14_dual_ilp_cap96_createx.out | 2183.93 | 2182.43 | 2185.54 | 6 |
| v14_dual_ilp_cap96_market.out | 1064.54 | 1030.29 | 1114.40 | 6 |
| v14_dual_ilp_createx.out | 2192.95 | 2190.77 | 2194.49 | 6 |
| v14_dual_ilp_market.out | 6886.98 | 6878.61 | 6892.01 | 6 |
| v1_u4_createx.out | 2209.92 | 2208.64 | 2211.06 | 6 |
| v1_u4_market.out | 6905.41 | 6894.47 | 6920.36 | 6 |

## /tmp/k_exp/b4b

| file | avg MH/s | min | max | n |
|---|---:|---:|---:|---:|
| run2_b4b_cx_opt_80c_createx.out | 2485.16 | 2482.67 | 2486.83 | 9 |
| run2_b4b_cx_opt_84r_createx.out | 2504.98 | 2502.18 | 2508.20 | 9 |
| run2_b4b_cx_opt_84r_g_createx.out | 2489.54 | 2487.42 | 2490.91 | 9 |
| run2_b4b_cx_opt_84r_market.out | 7612.35 | 7606.20 | 7618.20 | 9 |
| run2_ref_theta96_fix_createx.out | 2300.83 | 2293.56 | 2304.01 | 9 |
| run_b4b_createx_opt_createx.out | 2499.90 | 2496.23 | 2502.82 | 9 |
| run_b4b_createx_opt_market.out | 7615.31 | 7606.69 | 7623.19 | 9 |
| run_b4b_fused_cap128_market.out | 7608.09 | 7600.23 | 7615.78 | 9 |
| run_b4b_fused_theta_market.out | 7609.26 | 7607.63 | 7612.85 | 9 |
| run_b4b_inplace4_c80_market.out | 7316.71 | 7312.73 | 7319.80 | 9 |
| run_b4b_inplace4_c96_market.out | 7504.55 | 7497.80 | 7508.89 | 9 |
| run_b4b_inplace4_market.out | 7546.70 | 7536.67 | 7554.31 | 9 |
| run_b4b_named_unroll_market.out | 7340.28 | 7313.21 | 7394.55 | 9 |
| run_ref_theta96_fix_createx.out | 2292.23 | 2290.39 | 2294.49 | 9 |
| run_ref_theta96_fix_market.out | 7619.78 | 7616.03 | 7624.99 | 9 |

## /tmp/k_exp/b5

| file | avg MH/s | min | max | n |
|---|---:|---:|---:|---:|
| run_b5_fg_outer_c128_market.out | 7610.88 | 7606.06 | 7616.73 | 9 |
| run_b5_fg_outer_market.out | 7613.17 | 7607.12 | 7617.61 | 9 |
| run_b5_merged_u22_market.out | 7594.08 | 7587.03 | 7602.24 | 9 |
| run_b5_merged_u2_market.out | 7509.99 | 7503.55 | 7519.54 | 9 |
| run_b5_merged_u4_market.out | 7467.89 | 7458.32 | 7476.07 | 9 |
| run_b5_u2_c128_market.out | 7493.72 | 7482.91 | 7504.42 | 9 |
| run_b5_u2_market.out | 7537.75 | 7510.92 | 7550.66 | 9 |
| run_ref_theta96_fix_market.out | 7638.39 | 7632.87 | 7643.99 | 9 |
| runw_cx_b4b_84r_createx.out | 2482.17 | 2480.06 | 2485.57 | 9 |
| runw_cx_b4b_84r_r2_createx.out | 2476.80 | 2475.07 | 2478.53 | 9 |
| runw_cx_u2_84r_createx.out | 2471.91 | 2468.29 | 2474.89 | 9 |
| runw_cx_u2_lb6_createx.out | 2466.39 | 2464.23 | 2469.17 | 9 |
| runw_cx_unroll_lb5_createx.out | 2490.14 | 2487.53 | 2492.65 | 9 |
| runw_mkt_fg_outer_market.out | 7555.68 | 7546.38 | 7564.82 | 9 |
| runw_mkt_merged_u22_market.out | 7592.02 | 7581.11 | 7601.21 | 9 |
| runw_mkt_mrg_u22_c_market.out | 7593.57 | 7584.60 | 7599.55 | 9 |
| runw_mkt_theta96_1_market.out | 7562.52 | 7554.47 | 7571.33 | 9 |
| runw_mkt_theta96_2_market.out | 7560.39 | 7554.32 | 7566.61 | 9 |

## /tmp/k_exp/ext_bench

| file | avg MH/s | min | max | n |
|---|---:|---:|---:|---:|
| run_epic_nonvol_market.out | 6946.13 | 6941.01 | 6950.25 | 8 |
| run_epic_orig_market.out | 6949.21 | 6943.96 | 6955.15 | 8 |
| run_hunjixin_coop_market.out | 555.83 | 554.72 | 556.22 | 9 |
| run_mrspike_market.out | 6545.98 | 6542.40 | 6551.03 | 9 |
| run_pfft_valid_rc_market.out | 6270.00 | 6265.66 | 6273.47 | 9 |
| run_ref_base_market.out | 6789.84 | 6785.23 | 6797.92 | 8 |
| run_ref_theta96_fix_market.out | 7571.60 | 7564.75 | 7578.56 | 9 |
| run_tpruvot_market.out | 7169.29 | 7156.89 | 7181.06 | 8 |

## /tmp/k_exp/sass_audit

| file | avg MH/s | min | max | n |
|---|---:|---:|---:|---:|
| run_ref_hoist14_createx.out | 2243.28 | 2241.02 | 2246.22 | 9 |
| run_ref_hoist14_market.out | 7499.16 | 7491.51 | 7505.16 | 9 |
| run_rotl_prmt_market.out | 7443.98 | 7437.05 | 7449.93 | 9 |
| run_rotl_shf_market.out | 7453.28 | 7445.07 | 7461.63 | 9 |
| run_theta96_bicold_createx.out | 2272.93 | 2271.10 | 2275.03 | 9 |
| run_theta96_bicold_market.out | 7601.75 | 7592.64 | 7610.03 | 9 |
| run_theta96_fix_createx.out | 2271.64 | 2268.82 | 2273.50 | 9 |
| run_theta96_fix_market.out | 7642.18 | 7636.48 | 7649.66 | 9 |
| run_theta96_market.out | 7642.52 | 7635.38 | 7652.74 | 9 |

# LAMPIRAN B - Register / Spill (ptxas -v, sm_120 kecuali disebut)

- /tmp/k_exp/b4b/build_bin_b4b_createx_opt.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=0B

- /tmp/k_exp/b4b/build_bin_b4b_fused_cap128.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=127; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/b4b/build_bin_b4b_fused_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=92 | max_stack=128B

- /tmp/k_exp/b4b/build_bin_b4b_fused_theta.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=24B

- /tmp/k_exp/b4b/build_bin_b4b_inplace4.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=114; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/b4b/build_bin_b4b_inplace4_cap64.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=64; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=64 | max_stack=216B

- /tmp/k_exp/b4b/build_bin_b4b_inplace4_cap80.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=80; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=80 | max_stack=72B

- /tmp/k_exp/b4b/build_bin_b4b_inplace4_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/b4b/build_bin_b4b_named_unroll.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=134; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/b4b/build_createx_c80.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=80; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=80 | max_stack=176B

- /tmp/k_exp/b5/build_bin_b5_fg_outer.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=132; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=132; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=78 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_fg_outer_c128.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=120; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=120; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_merged_u2.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=130; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=130; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_merged_u22.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=130; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=130; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=80 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_merged_u4.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=106; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=110; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_u2.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=132; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=132; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=0B

- /tmp/k_exp/b5/build_bin_b5_u2_c128.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=124; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=124; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=0B

- /tmp/k_exp/b5/build_merged_u22_c128.log: _Z19grind_market_kernelILb0EEv9DevTables[sm_120] regs=128; _Z19grind_market_kernelILb1EEv9DevTables[sm_120] regs=128; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=0B

- /tmp/k_exp/b5_cx/build_bin_cx_u2.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=0B

- /tmp/k_exp/b5_cx/build_bin_cx_u2_lb6.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=80 | max_stack=0B

- /tmp/k_exp/b5_cx/build_bin_cx_unroll_lb5.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=94 | max_stack=0B

- /tmp/k_exp/build_b4_hoist14_base.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist14_cap112.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=112; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=94 | max_stack=32B

- /tmp/k_exp/build_b4_hoist14_cap128.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=125; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=92 | max_stack=24B

- /tmp/k_exp/build_b4_hoist8.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=128; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist8_cap128.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=116; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=92 | max_stack=24B

- /tmp/k_exp/build_b4_hoist8_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=96 | max_stack=56B

- /tmp/k_exp/build_b4_hoist_dlcmca.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_dopt.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_eo64.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_g6800.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_t64.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_t96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_b4_hoist_vec.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_base.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=100; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_bi_nolut.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=112; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_bi_r0_h_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=96 | max_stack=104B

- /tmp/k_exp/build_bi_r0_hoist.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_bi_u1_cap104.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=102; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=94 | max_stack=24B

- /tmp/k_exp/build_bi_u1_cap80.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=80; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=80 | max_stack=72B

- /tmp/k_exp/build_bi_u1_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=96 | max_stack=24B

- /tmp/k_exp/build_bi_u1_inl.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=112; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=77 | max_stack=0B

- /tmp/k_exp/build_bi_u2.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=84 | max_stack=24B

- /tmp/k_exp/build_bi_u3.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_bi_u6.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=104; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_drc_u11.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=102; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_drc_u11_inltail.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=102; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=89 | max_stack=0B

- /tmp/k_exp/build_drc_u4_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=94; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=90 | max_stack=24B

- /tmp/k_exp/build_v11_bi_fix_u1.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=112; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_fix_u11.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_fix_u22.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=104; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_fix_u4.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_fix_u4_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=94; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_v11_bi_u1.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=112; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_u11.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_u22.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=104; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_u4.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=106; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v11_bi_u4_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=94; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_v12_u32_prmt.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=102; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v12_u32_prmt_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=92; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=90 | max_stack=24B

- /tmp/k_exp/build_v12_u32_prmt_u11.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=110; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_v13_r0_hoist.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=128; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v13_r0_hoist_u11.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=126; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=88 | max_stack=24B

- /tmp/k_exp/build_v14_dual_ilp.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=159; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/build_v14_dual_ilp_cap128.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=128; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=92 | max_stack=72B

- /tmp/k_exp/build_v14_dual_ilp_cap96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=96; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=90 | max_stack=456B

- /tmp/k_exp/build_v1_u4.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=92; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/ext_bench/build_epic.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=121; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=77 | max_stack=24B

- /tmp/k_exp/ext_bench/build_epic_nonvol.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=121; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=77 | max_stack=24B

- /tmp/k_exp/ext_bench/build_hunjixin.log: _Z24hunjixin_coop_88b_kernelILb0EEvjjjP8[sm_120] regs=38; _Z24hunjixin_coop_88b_kernelILb1EEvjjjP8[sm_120] regs=36; _Z23hunjixin_vec_88b_kernelILb1EEvPm[sm_120] regs=30; _Z23hunjixin_vec_88b_kernelILb0EEvPm[sm_120] regs=30 | max_stack=0B

- /tmp/k_exp/ext_bench/build_mrspike.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=86; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/ext_bench/build_pfft.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=94; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/ext_bench/build_tpruvot.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=120; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=79 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_prmt_sm120.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=138; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_prmt_sm120a.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120a] regs=138; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120a] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_prmt_sm89.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_89] regs=123; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_89] regs=80 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_shf_sm120.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=138; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_sm120.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_sm120a.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120a] regs=140; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120a] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_t_sm89.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_89] regs=123; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_89] regs=80 | max_stack=24B

- /tmp/k_exp/sass_audit/build_test_theta96.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=136; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=86 | max_stack=24B

- /tmp/k_exp/sass_audit/build_test_theta96_bicold.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=121; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=78 | max_stack=0B

- /tmp/k_exp/sass_audit/build_test_theta96_fix.log: _Z19grind_market_kernel9DevTablesjjjjjP8[sm_120] regs=138; _Z20grind_createx_kernel9DevTablesjjjjP8[sm_120] regs=78 | max_stack=0B

# LAMPIRAN C - Checksum

- /tmp/k_exp/k_base.cu: 90e2b5099b75005b6626deb884165d91c2b7655be9b14a39fd3b2c99a141ffad
- /tmp/k_exp/k_best.cu: e360408ec08b9408f805406ce99a154414286f02da7d74853a3a354a2aa200b3
- /tmp/k_exp/k_best_256.cu: 362f6818e5a2bb7736ba4a78660a9e91346d2a30ca0adece032b36b01a7a9ba7
