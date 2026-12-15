# tacit-keccak-research

Riset optimasi hashrate CUDA untuk Tacit Salt (Keccak-256, mode market & createx) di RTX 5090 (sm_120).

- Laporan lengkap: report/RISET_OPTIMASI_KECCAK_TACIT_SALT.md
- k_base.cu : kernel produksi awal (sha256 90e2b509...ffad)
- k_best.cu : kernel final (sha256 e360408e...00b3), market +11.75% / createx +21.38% (warmed A-B-A, 500 W)
- k_best_256.cu : varian untuk --threads 256
- b4b/, b5/, b5_cx/, sass_audit/ : varian pendukung

Catatan: k_best.cu memakai __launch_bounds__(128, N), tidak bisa diluncurkan dengan --threads > 128.
Belum diuji kirim live ke API Tacit dan belum diukur di GPU selain RTX 5090.
